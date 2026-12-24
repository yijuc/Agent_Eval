"""The launch check: only a Quant request that an owner already started, with the plan hash that matches, starts by itself."""

import copy
import unittest

from evallib import db as dbm
from evallib import evalplan, intake, launch, planrecord
from evallib import hosts as hostmod
from evallib.common import REPO_ROOT
from tests.test_intake import BLOCK, CHECKPOINT, FORM, REVISION, block, issue

OWNERS = ["yijuc"]
PLAN_HASH = "5f3a9c1e2b7d"


def comment(cid, author, body, at, bot=False, editor=""):
    return {"id": cid, "author": author, "bot": bot, "editor": editor, "at": at, "body": body}


def quant_facts(start_author="yijuc", plan_hash=PLAN_HASH, start_at="2026-12-24T02:00:00Z", editor="", plan_author="github-actions[bot]",
              start_text="/run-quant plan 42-2"):
    marker = f"<!-- agent-quant:plan id=42-2 hash={plan_hash} body=0123456789ab db=unknown revision=unknown -->"
    return {"number": 42, "state": "open", "body": "", "created_at": "", "edited_at": "", "comments": [
        comment(1, plan_author, marker + "\nQuant plan", "2026-12-24T01:00:00Z",
                bot=plan_author.endswith("[bot]")),
        comment(2, start_author, start_text, start_at, editor=editor)]}


class LaunchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings, cls.hosts = launch.load_settings(), hostmod.load()
        cls.database = dbm.load()

    def plan(self, body, number):
        req, problems, _ = intake.request(issue(body, number))
        self.assertEqual(problems, [])
        return req, evalplan.build(req, self.database, self.hosts, REVISION)

    def decide(self, body, number, facts=None, quant=None):
        req, plan = self.plan(body, number)
        iss = issue(body, number)
        facts = facts or {"number": number, "comments": []}
        return launch.decide(iss, {**facts, "number": number}, req, plan, self.settings, self.hosts, OWNERS, quant)

    def test_a_quant_request_with_a_matching_plan_hash_and_an_owner_start_runs(self):
        d = self.decide(block(), 11, quant=quant_facts())
        self.assertEqual((d["action"], d["trigger"], d["started_by"]), ("run", "quant-start", "yijuc"))

    def test_without_an_owner_start_it_waits_for_the_approver(self):
        for facts, why in ((quant_facts(start_author="someone"), "no owner started Quant plan 42-2"),
                           (quant_facts(editor="mallory"), "no owner started Quant plan 42-2"),
                           (quant_facts(start_at="2026-12-24T00:30:00Z"), "no owner started Quant plan 42-2"),
                           (quant_facts(start_text="/run-quant plan 42-2 please"), "no owner started Quant plan 42-2"),
                           (quant_facts(plan_hash="aaaaaaaaaaaa"), "is not the hash aaaaaaaaaaaa"),
                           (quant_facts(plan_author="mallory"), "has no plan comment 42-2"),
                           (None, "could not be read")):
            d = self.decide(block(), 11, quant=facts)
            self.assertEqual(d["action"], "wait", why)
            self.assertIn(why, " ".join(d["reasons"]))
            self.assertEqual(d["approver"], "yijuchen")

    def test_the_whitelist_still_applies_to_a_started_quant_request(self):
        for body, why in ((block().replace("hjbog2", "node1").replace("mi308x", "mi308x"), "machine"),
                          (block().replace("questions: 100", "questions: 5000"), "questions")):
            req, problems, _ = intake.request(issue(body, 11))
            if req is None:
                self.assertTrue(problems)
                continue
            plan = evalplan.build(req, self.database, self.hosts, REVISION)
            d = launch.decide(issue(body, 11), {"number": 11, "comments": []}, req, plan, self.settings, self.hosts, OWNERS,
                              quant_facts())
            self.assertEqual(d["action"], "wait", why)
        other = copy.deepcopy(self.settings)
        other["whitelist"]["models"] = ["Qwen/Qwen3-0.6B-FP8"]
        req, plan = self.plan(block(), 11)
        d = launch.decide(issue(block(), 11), {"number": 11, "comments": []}, req, plan, other, self.hosts, OWNERS, quant_facts())
        self.assertEqual(d["action"], "wait" if "*" not in (self.hosts["machines"]["hjbog2"].get("models") or []) else "run")

    def test_a_human_filed_issue_waits_even_when_everything_fits(self):
        d = self.decide(FORM.format(checkpoint=CHECKPOINT), 7)
        self.assertEqual(d["action"], "wait")
        self.assertIn("waits for the approver", d["reasons"][0])

    def test_an_owner_start_comment_on_the_eval_issue_runs_the_plan_it_names(self):
        req, plan = self.plan(FORM.format(checkpoint=CHECKPOINT), 7)
        body = FORM.format(checkpoint=CHECKPOINT)
        rec = {"id": "7-1", "seq": 1, "hash": planrecord.plan_hash(plan), "body": planrecord.body_hash(body)}
        facts = {"number": 7, "comments": [
            comment(1, "github-actions[bot]", planrecord.marker(rec) + "\nplan", "2026-12-24T01:00:00Z", bot=True),
            comment(2, "yijuc", "/run-eval plan 7-1", "2026-12-24T02:00:00Z")]}
        d = launch.decide(issue(body, 7), facts, req, plan, self.settings, self.hosts, OWNERS, None)
        self.assertEqual((d["action"], d["trigger"], d["plan_id"]), ("run", "owner-start", "7-1"))
        stale = copy.deepcopy(facts)
        stale["comments"][0]["body"] = stale["comments"][0]["body"].replace(rec["hash"], "0" * 12)
        d = launch.decide(issue(body, 7), stale, req, plan, self.settings, self.hosts, OWNERS, None)
        self.assertEqual(d["action"], "wait")
        self.assertIn("changed", " ".join(d["reasons"]))
        d = launch.decide(issue(body + "\nmore", 7), facts, req, plan, self.settings, self.hosts, OWNERS, None)
        self.assertIn("issue body changed", " ".join(d["reasons"]))

    def test_the_config_files_are_consistent(self):
        self.assertEqual(launch.settings_problems(self.settings, self.hosts), [])
        self.assertEqual(hostmod.problems(self.hosts, self.database), [])
        self.assertEqual(launch.load_owners(), OWNERS)
        for name in ("node1", "node2", "node3", "mi355m1405"):
            self.assertFalse(hostmod.has_run_settings(self.hosts["machines"][name]), name)
        self.assertEqual(set(self.hosts["machines"]), {"hjbog1", "hjbog2", "node1", "node2", "node3", "mi355m1405"})

    def test_a_bot_comment_is_never_a_start(self):
        facts = quant_facts(start_author="github-actions[bot]")
        facts["comments"][1]["bot"] = True
        self.assertEqual(self.decide(block(), 11, quant=facts)["action"], "wait")


if __name__ == "__main__":
    unittest.main()
