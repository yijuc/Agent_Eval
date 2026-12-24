"""`record`: a finished job becomes a proposal with the eval, its per-item file, the source model's baseline and the paired
comparison; applying it leaves a database that passes `db check`."""

import json
import unittest
from pathlib import Path

from evallib import baseline as bl
from evallib import db as dbm
from evallib import evalplan, generate, intake, proposals, yamlio
from evallib import hosts as hostmod
from tests.helpers import ScratchRepo, run_cli
from tests.test_intake import CHECKPOINT, FORM, REVISION, issue


def write_run(directory: Path, correct: list[bool], image: str, sglang="0.5.6") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    spec = bl.BENCHMARKS["gsm8k"]
    n = len(correct)
    with open(directory / "gsm8k-items.jsonl", "w", encoding="utf-8") as fh:
        for i, ok in enumerate(correct):
            fh.write(json.dumps({"id": f"test-{i:04d}", "correct": ok, "truncated": False, "pred": 1, "label": 1}) + "\n")
    summary = {"benchmark": "gsm8k", "n": n, "correct": sum(correct), "accuracy": sum(correct) / n, "invalid": 0.0,
               "truncated": 0, "parallel": 128, "latency_s": 12.5, "harness_sha256": bl.harness_sha(),
               "dataset": {**spec["dataset"], "subset": f"first-{n}"},
               "eval": {"questions": n, **spec["eval"]}}
    (directory / "gsm8k-summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (directory / "conditions.json").write_text(json.dumps({"tp": 1, "gpus": "0", "image": image, "sglang_version": sglang,
                                                           "server_args": ""}), encoding="utf-8")


class RecordTest(ScratchRepo):
    def job(self, questions=200):
        req, problems, _ = intake.request(issue(FORM.format(checkpoint=CHECKPOINT)), self.root)
        self.assertEqual(problems, [])
        req["questions"] = questions
        hosts = hostmod.load(self.root)
        plan = evalplan.build(req, dbm.load(self.root), hosts, REVISION)
        job_dir = self.root / "run" / "job"
        generate.generate(plan, hosts, job_dir, issue=7, repo_root=self.root)
        return job_dir, plan["serving"]["image"]

    def test_the_source_run_becomes_a_baseline_and_the_checkpoint_an_eval_compared_with_it(self):
        job_dir, image = self.job(questions=40)
        source = [i % 5 != 0 for i in range(40)]
        tested = [i % 5 != 0 and i % 7 != 0 for i in range(40)]
        write_run(job_dir / "results" / "source", source, image)
        write_run(job_dir / "results", tested, image)
        code, out, err = run_cli("record", str(job_dir), root=self.root)
        self.assertEqual((code, err), (0, ""))
        proposal_path = next((self.root / "db" / "proposals").glob("*.yml"))
        proposal = proposals.load(proposal_path)
        self.assertEqual([c["kind"] for c in proposal["changes"]], ["baseline", "eval"])
        eval_record = proposal["changes"][1]["record"]
        self.assertTrue(eval_record["id"].startswith("ev-"))
        self.assertEqual(eval_record["vs_baseline"]["baseline"], proposal["changes"][0]["record"]["id"])
        self.assertEqual(eval_record["vs_baseline"]["source_only"], 4)
        self.assertEqual(eval_record["score"]["n"], 40)
        ok, lines = proposals.apply(proposal_path, True, "tester", self.root)
        self.assertTrue(ok, lines)
        self.assertEqual(dbm.check(self.root), [])
        self.assertEqual(len(dbm.load(self.root).all("baseline")), 1)

    def test_a_job_without_results_says_what_to_run(self):
        job_dir, _ = self.job()
        code, out, err = run_cli("record", str(job_dir), root=self.root)
        self.assertEqual(code, 2)
        self.assertIn("run ./run.sh", err)

    def test_compare_reports_the_paired_delta(self):
        job_dir, image = self.job(questions=40)
        write_run(job_dir / "results" / "source", [True] * 30 + [False] * 10, image)
        write_run(job_dir / "results", [True] * 25 + [False] * 15, image)
        code, out, err = run_cli("eval", "compare", str(job_dir), root=self.root)
        self.assertEqual(code, 0, err)
        self.assertIn("delta -12.50", out)
        self.assertIn("McNemar", out)


if __name__ == "__main__":
    unittest.main()
