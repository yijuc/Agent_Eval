"""Accuracy baselines and evals: the fingerprint, matching and why a baseline does not match, the per-item files, the paired
comparison, and what db check holds them to."""

import gzip
import importlib.util
import json
import shutil
import unittest

from evallib import baseline as bl
from evallib import db
from evallib.common import REPO_ROOT, EvalError
from tests.helpers import ScratchRepo

IMAGE = "rocm/sgl-dev:eval"


def rows(correct: list[bool], truncated: tuple[int, ...] = ()) -> list[dict]:
    return [{"id": f"test-{i:04d}", "correct": c, "score": 1.0 if c else 0.0, "truncated": i in truncated}
            for i, c in enumerate(correct)]


def fingerprint(database, arch="gfx942", sglang="0.5.6", **eval_settings) -> dict:
    return bl.fingerprint("gsm8k", "Qwen/Qwen3-0.6B", "c" * 40, arch, bl.arch_fp8(database, arch), IMAGE, sglang,
                          settings=eval_settings or None)


class FingerprintTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.database = db.load()

    def test_the_key_is_the_sha256_of_the_canonical_fingerprint(self):
        fp = fingerprint(self.database)
        shuffled = json.loads(json.dumps(fp, sort_keys=True))
        self.assertEqual(bl.key(fp), bl.key(dict(reversed(list(shuffled.items())))))
        self.assertEqual(len(bl.key(fp)), bl.KEY_LEN)
        self.assertNotEqual(bl.key(fp), bl.key(fingerprint(self.database, shots=8)))

    def test_the_gpu_part_is_the_architecture_and_its_fp8_encoding(self):
        self.assertEqual(fingerprint(self.database)["gpu"], {"arch": "gfx942", "fp8": "e4m3fnuz"})
        self.assertEqual(fingerprint(self.database, arch="gfx950")["gpu"], {"arch": "gfx950", "fp8": "e4m3fn"})
        self.assertNotIn("device", json.dumps(fingerprint(self.database)))

    def test_differences_name_each_field_and_a_run_not_made_yet_matches_any_sglang(self):
        stored = fingerprint(self.database)
        wanted = bl.fingerprint("gsm8k", "Qwen/Qwen3-0.6B", "c" * 40, "gfx942", "e4m3fnuz", IMAGE)
        self.assertNotIn("sglang", wanted["serving"])
        self.assertEqual(bl.differences(wanted, stored), [])
        self.assertEqual(bl.differences(fingerprint(self.database, sglang="0.5.7"), stored),
                         [{"field": "serving.sglang", "wanted": "0.5.7", "have": "0.5.6"}])
        other = fingerprint(self.database, arch="gfx950", shots=8)
        self.assertEqual([d["field"] for d in bl.differences(other, stored)], ["eval.shots", "gpu.arch", "gpu.fp8"])

    def test_the_gpu_client_pins_the_same_dataset_and_prompt(self):
        spec = importlib.util.spec_from_file_location("eval_bench", REPO_ROOT / "gpu" / "eval_bench.py")
        client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(client)
        gsm8k = bl.BENCHMARKS["gsm8k"]
        self.assertEqual(client.GSM8K, {k: v for k, v in gsm8k["dataset"].items() if k != "name"})
        self.assertEqual((client.STOP, client.PROMPT), (gsm8k["eval"]["stop"], gsm8k["eval"]["prompt"]))

    def test_the_eval_settings_include_the_prompt_mode_sampling_and_judge(self):
        settings = fingerprint(self.database)["eval"]
        self.assertEqual({k: settings[k] for k in ("questions", "shots", "max_new_tokens", "prompt", "judge")},
                         {"questions": 200, "shots": 5, "max_new_tokens": 512, "prompt": "few-shot-completion", "judge": None})
        self.assertEqual(settings["sampling"], {"temperature": 0.0})
        self.assertEqual(fingerprint(self.database)["benchmark"]["subset"], "first-200")


class ItemsTest(unittest.TestCase):
    def test_the_packed_file_is_the_same_bytes_for_the_same_rows(self):
        data = bl.pack(rows([True, False, True], truncated=(1,)))
        self.assertEqual(data, bl.pack(list(reversed(rows([True, False, True], truncated=(1,))))))
        self.assertEqual(data[4:8], b"\0\0\0\0", "no time in the gzip header")
        self.assertEqual(bl.unpack(data), rows([True, False, True], truncated=(1,)))
        text = gzip.decompress(data).decode()
        self.assertEqual(text.splitlines()[1], '{"correct":false,"id":"test-0001","score":0.0,"truncated":true}')

    def test_bad_rows_are_refused(self):
        for bad, why in (([{"id": "a", "correct": "yes"}], "true or false"), ([{"correct": True}], "string id"),
                         ([{"id": "a", "correct": True}, {"id": "a", "correct": True}], "more than once"),
                         ([{"id": "a", "correct": True, "score": 2}], "from 0 to 1")):
            with self.assertRaises(EvalError) as caught:
                bl.normalize(bad)
            self.assertIn(why, str(caught.exception))


class PairedTest(unittest.TestCase):
    def test_delta_standard_error_and_discordant_counts(self):
        source = rows([True] * 6 + [False] * 4, truncated=(9,))
        test = rows([True] * 4 + [False, False, True, False, False, False])
        stats = bl.paired(source, test)
        self.assertEqual((stats["n"], stats["both"], stats["neither"], stats["source_only"], stats["test_only"]), (10, 4, 3, 2, 1))
        self.assertAlmostEqual(stats["delta"], -0.1)
        # The per-item differences are 0 (7 items), -1 (2) and +1 (1): sample variance 2.9 / 9 over n = 10.
        self.assertAlmostEqual(stats["se"], (2.9 / 9 / 10) ** 0.5)
        self.assertAlmostEqual(stats["mcnemar_p"], 1.0)
        self.assertEqual((stats["source_truncated"], stats["test_truncated"]), (1, 0))
        lines = bl.paired_lines(stats, "GSM8K")
        self.assertEqual(lines[1], "  delta -10.00 ± 17.95 points (± is the standard error of the paired difference; "
                                   "95% interval -45.18 to +25.18)")
        self.assertIn("2 right only in the source run, 1 right only in the quantized run", lines[2])

    def test_a_lopsided_split_has_a_small_mcnemar_p(self):
        stats = bl.paired(rows([True] * 20), rows([False] * 10 + [True] * 10))
        self.assertAlmostEqual(stats["mcnemar_p"], 2 / 2 ** 10)

    def test_the_runs_must_have_the_same_items(self):
        with self.assertRaises(EvalError) as caught:
            bl.paired(rows([True, True]), rows([True]))
        self.assertIn("1 only in the source run", str(caught.exception))


class BaselineRecordsTest(ScratchRepo):
    def baseline(self, correct: list[bool], status="trial", arch="gfx942", **eval_settings) -> dict:
        database = db.load(self.root)
        fp = fingerprint(database, arch=arch, **eval_settings)
        run = {"rows": rows(correct)}
        record, data = bl.new_record(fp, run, "2026-12-20", "2026-12-20",
                                     {"id": "test-run", "kind": "measurement", "ref": "a test", "date": "2026-12-20"},
                                     {"device": "mi308x" if arch == "gfx942" else "mi355x", "tp": 1})
        record["status"] = status
        self.write_yaml(f"db/baselines/{record['id']}.yml", record)
        (self.root / "db" / "baselines" / record["items"]["file"]).write_bytes(data)
        return record

    def eval_with(self, base: dict, correct: list[bool], **change) -> dict:
        rid = "ev-20261221-qwen3-gsm8k-0001"
        data = bl.pack(rows(correct))
        stats = bl.paired(bl.unpack((self.root / "db" / "baselines" / base["items"]["file"]).read_bytes()), rows(correct))
        got = bl.summary(rows(correct))
        record = {"id": rid, "benchmark": "gsm8k", "status": "trial", "source": "live",
                  "subject": {"kind": "quantized_checkpoint", "model": "Qwen/Qwen3-0.6B", "model_revision": "c" * 40,
                              "checkpoint": "/mnt/md0/x", "manifest_sha256": None, "quant_ref": None},
                  "key": base["key"], "fingerprint": base["fingerprint"],
                  "score": {"accuracy": got["accuracy"], "n": got["n"], "truncated": got["truncated"], "invalid": 0.0},
                  "items": bl.items_entry(bl.items_file(rid), data, rows(correct)),
                  "vs_baseline": {**bl.vs_baseline(base, stats), **change}, "conditions": {"tp": 1},
                  "measured": "2026-12-21", "recorded": "2026-12-21"}
        self.write_yaml(f"db/evals/{rid}.yml", record)
        (self.root / "db" / "evals" / bl.items_file(rid)).write_bytes(data)
        return record

    def problems(self) -> list[str]:
        return [str(p) for p in db.check(self.root)]

    def test_a_baseline_and_a_paired_result_pass_the_check(self):
        base = self.baseline([True, True, False, True])
        self.eval_with(base, [True, False, False, True])
        self.assertEqual(self.problems(), [])
        stored = db.load(self.root)
        self.assertEqual(stored.get("baseline", base["id"])["summary"], {"n": 4, "correct": 3, "accuracy": 0.75, "truncated": 0})
        self.assertEqual(bl.baseline_rows(stored, base), rows([True, True, False, True]))

    def test_the_check_names_what_does_not_hold(self):
        base = self.baseline([True, True, False, True])
        self.eval_with(base, [True, False, False, True], delta=-0.5)
        self.edit_yaml(f"db/baselines/{base['id']}.yml", lambda r: r.update(key="0" * 16))
        (self.root / "db" / "baselines" / "stray.items.jsonl.gz").write_bytes(bl.pack(rows([True])))
        text = "\n".join(self.problems())
        self.assertIn(f"key {'0' * 16} is not the fingerprint's", text)
        self.assertIn("vs_baseline: key", text)
        self.assertIn("vs_baseline: delta is -0.5, the items give -0.25", text)
        self.assertIn("db/baselines/stray.items.jsonl.gz: no record names this items file", text)

    def test_an_items_file_that_changed_is_caught(self):
        base = self.baseline([True, False])
        (self.root / "db" / "baselines" / base["items"]["file"]).write_bytes(bl.pack(rows([True, True])))
        text = "\n".join(self.problems())
        self.assertIn(f"sha256 of {base['items']['file']} is", text)
        self.assertIn("correct is 1, the items give 2", text)

    def test_two_baselines_with_one_fingerprint_need_a_superseded_one(self):
        first = self.baseline([True, False])
        second = dict(first, id="second-copy", items=dict(first["items"], file="second-copy.items.jsonl.gz"))
        self.write_yaml("db/baselines/second-copy.yml", second)
        shutil.copy(self.root / "db" / "baselines" / first["items"]["file"],
                    self.root / "db" / "baselines" / "second-copy.items.jsonl.gz")
        self.assertIn(f"has the fingerprint of baseline {first['id']}", "\n".join(self.problems()))
        self.edit_yaml("db/baselines/second-copy.yml", lambda r: r.update(status="superseded", superseded_by=first["id"]))
        self.assertEqual(self.problems(), [])

    def test_matching_prefers_a_confirmed_baseline_and_skips_a_superseded_one(self):
        trial = self.baseline([True, False])
        database = db.load(self.root)
        wanted = bl.fingerprint("gsm8k", "Qwen/Qwen3-0.6B", "c" * 40, "gfx942", "e4m3fnuz", IMAGE)
        self.assertEqual(bl.find(database, wanted)["id"], trial["id"])
        self.edit_yaml(f"db/baselines/{trial['id']}.yml", lambda r: r.update(status="superseded", superseded_by=trial["id"]))
        self.assertIsNone(bl.find(db.load(self.root), wanted))

    def test_a_baseline_is_found_by_architecture_and_the_reason_names_the_field(self):
        base = self.baseline([True, False])
        database = db.load(self.root)
        same_arch = bl.decide(database, "gsm8k", "Qwen/Qwen3-0.6B", "c" * 40, "gfx942", IMAGE)
        self.assertEqual((same_arch["baseline"], same_arch["key"]), (base["id"], base["key"]))
        other = bl.decide(database, "gsm8k", "Qwen/Qwen3-0.6B", "c" * 40, "gfx950", IMAGE)
        self.assertIsNone(other["baseline"])
        self.assertEqual((other["closest"], [d["field"] for d in other["differs"]]), (base["id"], ["gpu.arch", "gpu.fp8"]))
        self.assertEqual(bl.decision_lines(other)[1:], [f"  closest baseline {base['id']} differs in 2 field(s):",
                                                        "    gpu.arch: baseline gfx942, this job gfx950",
                                                        "    gpu.fp8: baseline e4m3fnuz, this job e4m3fn"])


if __name__ == "__main__":
    unittest.main()
