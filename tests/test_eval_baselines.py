"""GSM8K runs of generated jobs on a stand-in GPU host (tests/fake_gpu_host.py: docker, rocm-smi and an sglang server
whose answers are synthetic): the source model runs once and its baseline is proposed with its per-item file, a later
job reads that stored baseline instead of running the source again, and a changed eval setting names the field that
differs and asks for a source run."""

import json
import os
import socket
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from quantlib import analyze, db, generate, proposals, record
from quantlib import baseline as bl
from quantlib import plan as planm
from quantlib.common import REPO_ROOT
from tests import fake_gpu_host, synthetic
from tests.helpers import ScratchRepo, run_cli

REVISION = "e5be08033360965ceca7b0ffd72d521a51331ce0"
IMAGE = "rocm/sgl-dev:eval-test"
SOURCE, QUANTIZED = "Qwen3-src-bf16", "Qwen3-ptpc-out"
# The quantized checkpoint answers like the source model, with a tenth of its right answers made wrong and a few of its
# wrong ones made right.
PROFILES = {QUANTIZED: {"like": SOURCE, "worse": 0.1, "better": 0.04, "truncated": 0.0},
            SOURCE: {"wrong": 0.4, "truncated": 0.01}}
VALIDATED = {"ok": True, "tensors": 30, "bytes": 1000, "quant_method": "w8a8_fp8", "problems": []}


def gsm8k_file(path: Path, n: int = 210) -> None:
    """A GSM8K-format test file of ``n`` made-up questions with their reference answers."""
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(n):
            a, b = 3 + i, 7 + 2 * i
            fh.write(json.dumps({"question": f"Ann has {a} apples and gets {b} more. How many apples does she have now?",
                                 "answer": f"She has {a} + {b} = {a + b} apples.\n#### {a + b}"}) + "\n")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class EvalBaselineFlowTest(ScratchRepo):
    def setUp(self):
        super().setUp()
        self.host = self.root / "host"
        fake_gpu_host.install(self.host / "bin", self.host / "state")
        for name in (SOURCE, QUANTIZED):
            (self.host / "models" / name).mkdir(parents=True)
            (self.host / "models" / name / "config.json").write_text("{}")
        self.data = self.host / "gsm8k-test.jsonl"
        gsm8k_file(self.data)
        config, tensors = synthetic.qwen3_block_fp8(layers=2)
        self.analysis = analyze.analyze(config, tensors, model_id="Qwen/Qwen3-0.6B-FP8", revision=REVISION)
        groups = [{k: g[k] for k in ("id", "kind", "scope", "patterns")} for g in self.analysis["groups"]]
        self.write_yaml("db/models/qwen3-0.6b-fp8.yml", {
            "id": "qwen3-0.6b-fp8", "title": "Qwen3-0.6B-FP8", "hf_ids": ["Qwen/Qwen3-0.6B-FP8"], "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"], "params_b": {"total": 0.34}, "attention": "GQA, 16 heads, 8 KV heads",
            "layer_groups": groups, "sources": [{"id": "synthetic", "kind": "file", "ref": "tests/synthetic.py",
                                                 "date": "2026-12-20"}], "updated": "2026-12-20"})
        # The runs read the made-up test file, so a baseline is keyed by its sha256 instead of the published file's.
        pin = mock.patch.dict(bl.BENCHMARKS["gsm8k"]["dataset"],
                              {"revision": "local file", "sha256": bl.sha256(self.data.read_bytes())})
        pin.start()
        self.addCleanup(pin.stop)
        root = mock.patch("quantlib.cli_plan.REPO_ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)

    def job(self, name: str) -> Path:
        database = db.load(self.root)
        plan = planm.new_plan(self.analysis, database, "gfx942", device="mi308x", tp=1)
        job_dir = self.root / "run" / name
        generate.generate(plan, self.analysis, database, job_dir, str(self.host / "models" / SOURCE),
                          str(self.host / "models" / QUANTIZED), mount=str(self.host), image=IMAGE, eval_image=IMAGE)
        return job_dir

    def step(self, job_dir: Path, step: str, **env: str) -> str:
        env = {"PATH": f"{self.host / 'bin'}{os.pathsep}{os.environ['PATH']}", "HOME": str(self.host), "AQ_REPO": str(REPO_ROOT),
               "WORK_DIR": str(self.host / "work"), "PORT": str(free_port()), "GSM8K_DATA": str(self.data),
               "FAKE_GSM8K_DATA": str(self.data), "FAKE_SGLANG_PROFILES": json.dumps(PROFILES),
               "FAKE_SGLANG_VERSION": "0.5.6.post1", **env}
        got = subprocess.run([str(job_dir / "run.sh"), step], capture_output=True, text=True, env=env, timeout=300)
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        return got.stdout

    def apply(self, job_dir: Path) -> dict:
        (job_dir / "results" / "validate.json").write_text(json.dumps(VALIDATED))
        proposal, files, lines = record.build(job_dir, db.load(self.root))
        self.assertEqual(proposal["problems"], [])
        path = proposals.write(proposal, self.root, files=files)
        applied, out = proposals.apply(path, confirm=True, by="Owner", root=self.root)
        self.assertTrue(applied, out)
        self.assertEqual([str(p) for p in db.check(self.root)], [])
        return {"proposal": proposal, "lines": lines, "files": files}

    def test_the_source_runs_once_and_a_later_job_compares_with_its_stored_baseline(self):
        first = self.job("first")
        self.assertIn('SOURCE_EVAL="${SOURCE_EVAL:-1}"', (first / "env.sh").read_text())
        self.step(first, "eval")
        self.step(first, "eval-source")
        items = [json.loads(line) for line in (first / "results" / "gsm8k-items.jsonl").read_text().splitlines()]
        self.assertEqual((len(items), items[0]["id"]), (200, "test-0000"))
        self.assertEqual(set(items[0]) >= {"id", "correct", "score", "truncated"}, True)
        summary = json.loads((first / "results" / "source" / "gsm8k-summary.json").read_text())
        self.assertEqual((summary["eval"]["shots"], summary["dataset"]["revision"]), (5, "local file"))
        made = self.apply(first)
        changes = made["proposal"]["changes"]
        self.assertEqual([(c["op"], c["kind"]) for c in changes], [("add", "baseline"), ("add", "result")])
        base = changes[0]["record"]
        self.assertEqual((base["fingerprint"]["gpu"], base["metadata"]["device"], base["metadata"]["tp"]),
                         ({"arch": "gfx942", "fp8": "e4m3fnuz"}, "mi308x", 1))
        self.assertEqual(base["fingerprint"]["serving"], {"image": IMAGE, "sglang": "0.5.6.post1"})
        metric = changes[1]["record"]["accuracy"][0]
        self.assertEqual((metric["vs_baseline"]["baseline"], metric["vs_baseline"]["n"]), (base["id"], 200))
        self.assertIn("compared with the source run of this job (results/source)", "\n".join(made["lines"]))
        self.assertTrue((self.root / "db" / "baselines" / base["items"]["file"]).is_file())
        self.assertTrue((self.root / "db" / "results" / metric["items"]["file"]).is_file())

        code, out, _ = run_cli("db", "--root", str(self.root), "baselines", "--model", "Qwen/Qwen3-0.6B-FP8")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(f"{base['id']} [trial] key {base['key']}\n"), out)

        second = self.job("second")
        self.assertIn('SOURCE_EVAL="${SOURCE_EVAL:-0}"', (second / "env.sh").read_text())
        self.assertIn(f"baseline of Qwen/Qwen3-0.6B-FP8: {base['id']}", (second / "README.md").read_text())
        self.assertIn("eval-source: skipped", self.step(second, "eval-source"))
        self.assertFalse((second / "results" / "source").exists())
        self.step(second, "eval")
        code, out, _ = run_cli("eval", "compare", str(second))
        self.assertEqual(code, 0, out)
        self.assertIn(f"baseline {base['id']} (trial, measured {base['measured']} on mi308x, key {base['key']}) read from "
                      f"db/baselines/{base['items']['file']}: the source model is not run again", out)
        stored = db.load(self.root)
        stats = bl.paired(bl.baseline_rows(stored, stored.get("baseline", base["id"])),
                          bl.read_items(second / "results" / "gsm8k-items.jsonl"))
        self.assertLess(stats["delta"], 0)
        self.assertIn(f"  delta {stats['delta'] * 100:+.2f} ± {stats['se'] * 100:.2f} points", out)
        self.assertIn(f"discordant items: {stats['source_only']} right only in the source run", out)
        data = json.loads(run_cli("eval", "compare", str(second), "--json")[1])
        self.assertEqual((data["against"], data["baseline"], data["needs_source_run"]), ("baseline", base["id"], False))
        proposal, files, _ = record.build(second, stored)
        [change] = proposal["changes"]
        self.assertEqual(change["record"]["accuracy"][0]["vs_baseline"]["baseline"], base["id"])

        third = self.job("third")
        env_sh = third / "env.sh"
        env_sh.write_text(env_sh.read_text().replace("NUM_SHOTS=5", "NUM_SHOTS=3"))
        self.step(third, "eval")
        code, out, _ = run_cli("eval", "compare", str(third))
        self.assertEqual(code, 1, out)
        self.assertIn(f"  closest baseline {base['id']} differs in 1 field(s):\n    eval.shots: baseline 5, this run 3\n", out)
        self.assertIn("Run the source model once with the same settings: on the GPU host, `SOURCE_EVAL=1 ./run.sh "
                      "eval-source` in run/third", out)
        self.step(third, "eval-source", SOURCE_EVAL="1")
        proposal, files, _ = record.build(third, db.load(self.root))
        base3, result = (c["record"] for c in proposal["changes"])
        self.assertEqual(base3["fingerprint"]["eval"]["shots"], 3)
        self.assertEqual([d["field"] for d in bl.differences(base3["fingerprint"], base["fingerprint"])], ["eval.shots"])
        self.assertEqual(result["accuracy"][0]["vs_baseline"]["baseline"], base3["id"])
        self.assertEqual(sorted(files), sorted([base3["items"]["file"], result["accuracy"][0]["items"]["file"]]))

    def test_a_source_run_made_differently_is_not_compared(self):
        first = self.job("first")
        self.step(first, "eval-source")
        (first / "env.sh").write_text((first / "env.sh").read_text().replace("MAX_NEW_TOKENS=512", "MAX_NEW_TOKENS=256"))
        self.step(first, "eval")
        (first / "results" / "validate.json").write_text(json.dumps(VALIDATED))
        proposal, _, _ = record.build(first, db.load(self.root))
        self.assertIn("the source run (results/source) was not made like the checkpoint's run, so they are not compared: "
                      "eval.max_new_tokens 512 vs 256", "\n".join(proposal["problems"]))
        self.assertNotIn("vs_baseline", proposal["changes"][-1]["record"]["accuracy"][0])


class StagedFilesTest(ScratchRepo):
    def test_files_travel_with_the_proposal_and_land_next_to_the_record(self):
        rows = [{"id": "test-0000", "correct": True, "score": 1.0, "truncated": False}]
        database = db.load(self.root)
        fp = bl.fingerprint("gsm8k", "Qwen/Qwen3-0.6B", "c" * 40, "gfx942", "e4m3fnuz", IMAGE, "0.5.6")
        record_, data = bl.new_record(fp, {"rows": rows}, "2026-12-20", "2026-12-20",
                                      {"id": "test-run", "kind": "measurement", "ref": "a test", "date": "2026-12-20"},
                                      {"device": "mi308x", "tp": 1})
        change = {"op": "add", "kind": "baseline", "record": record_, "files": [record_["items"]["file"]]}
        proposal = proposals.new_proposal("2026-12-20-baseline", "A baseline.", [change], created_by="test")
        with self.assertRaises(Exception) as caught:
            proposals.write(proposal, self.root)
        self.assertIn(f"lists the files {record_['items']['file']} but was given none", str(caught.exception))
        path = proposals.write(proposal, self.root, files={record_["items"]["file"]: data})
        self.assertEqual((proposals.staged_dir(path) / record_["items"]["file"]).read_bytes(), data)
        self.assertEqual(proposals.dry_run(proposal, self.root), [f"the file {record_['items']['file']} of baseline "
                                                                  f"'{record_['id']}' is not in the proposal/"])
        bad = dict(change, files=["../escape.gz"])
        self.assertIn("files must list file names that start with the record id",
                      "\n".join(proposals.structure_problems(dict(proposal, changes=[bad]), db.load_schema(self.root))))
        applied, lines = proposals.apply(path, confirm=True, by="Owner", root=self.root)
        self.assertTrue(applied, lines)
        self.assertIn(f"    with file {record_['items']['file']}", lines)
        self.assertEqual((self.root / "db" / "baselines" / record_["items"]["file"]).read_bytes(), data)
        self.assertEqual(db.load(self.root).get("baseline", record_["id"])["summary"]["accuracy"], 1.0)
        code, out, _ = run_cli("db", "--root", str(self.root), "show", "baseline", record_["id"])
        self.assertEqual(code, 0)
        self.assertIn(f"key: {record_['key']}", out)


if __name__ == "__main__":
    unittest.main()
