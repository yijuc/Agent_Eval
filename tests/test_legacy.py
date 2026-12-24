"""The legacy imports (dsv41 and Kimi scores): imported as they are, fingerprint null, never paired with a baseline."""

import tempfile
import unittest
from pathlib import Path

from evallib import db as dbm
from evallib import legacy, yamlio
from evallib.common import REPO_ROOT
from tests.helpers import FIXTURES, ScratchRepo


class LegacyTest(unittest.TestCase):
    def test_the_committed_evals_are_what_the_import_gives(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "db" / "evals").mkdir(parents=True)
            written = legacy.import_all(FIXTURES / "legacy", Path(tmp))
            self.assertEqual(len(written), 4)
            for path in written:
                self.assertEqual(path.read_text(encoding="utf-8"), (REPO_ROOT / "db" / "evals" / path.name).read_text(encoding="utf-8"))

    def test_scores_and_conditions_are_those_of_the_quant_records(self):
        by_id = {r["id"]: r for r in dbm.load().all("eval")}
        self.assertEqual(sorted(by_id), ["ev-20261130-dsv41-flash-1017-fp4ptpc-gsm8k-0001",
                                         "ev-20261130-dsv41-flash-1017-fp4ptpc-gsm8k-0002",
                                         "ev-20261206-kimi-k2.5-w4a8-gsm8k-0001", "ev-20261206-kimi-k2.5-w4a8-gsm8k-0002"])
        tp8 = by_id["ev-20261130-dsv41-flash-1017-fp4ptpc-gsm8k-0001"]
        self.assertEqual((tp8["score"]["accuracy"], tp8["score"]["n"], tp8["score"]["repeats"]), (0.914, 1319, 2))
        self.assertEqual((tp8["conditions"]["tp"], tp8["conditions"]["shots"]), (8, "not recorded"))
        kimi = by_id["ev-20261206-kimi-k2.5-w4a8-gsm8k-0002"]
        self.assertEqual((kimi["score"]["accuracy"], kimi["conditions"]["kv_cache"], kimi["subject"]["manifest_sha256"]),
                         (0.936, "fp8_e4m3", None))
        for record in by_id.values():
            self.assertEqual((record["source"], record["status"], record["key"], record["fingerprint"]),
                             ("legacy-handoff", "trial", None, None))
            self.assertNotIn("items", record)

    def test_the_qwen3_score_is_not_imported(self):
        self.assertFalse(any("qwen3" in r["id"] for r in dbm.load().all("eval")))


class LegacyRulesTest(ScratchRepo):
    def test_a_legacy_eval_with_a_fingerprint_is_refused(self):
        self.edit_yaml("db/evals/ev-20261130-dsv41-flash-1017-fp4ptpc-gsm8k-0001.yml", lambda r: r.update(key="0" * 16))
        self.assertIn("no fingerprint", "\n".join(str(p) for p in dbm.check(self.root)))

    def test_a_live_eval_without_items_is_refused(self):
        def change(r):
            r.update(source="live", key="0" * 16, fingerprint={"model": {}})
        self.edit_yaml("db/evals/ev-20261130-dsv41-flash-1017-fp4ptpc-gsm8k-0001.yml", change)
        self.assertIn("needs its items", "\n".join(str(p) for p in dbm.check(self.root)))

    def test_an_eval_id_must_follow_the_pattern(self):
        path = self.root / "db" / "evals"
        old = path / "ev-20261130-dsv41-flash-1017-fp4ptpc-gsm8k-0001.yml"
        record = yamlio.load(old)
        record["id"] = "eval-1"
        old.unlink()
        yamlio.write(path / "eval-1.yml", record)
        self.assertIn("id must be ev-", "\n".join(str(p) for p in dbm.check(self.root)))


class DbCheckTest(unittest.TestCase):
    def test_the_repository_database_passes_the_check(self):
        from tests.helpers import run_cli

        code, out, err = run_cli("db", "check")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("db check: ok", out)


if __name__ == "__main__":
    unittest.main()
