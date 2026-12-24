"""gpu/aq-gpu-lock: per-GPU flock in ascending order and a FIFO queue, and the release when a job ends or dies."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from evallib.common import REPO_ROOT

LOCK = str(REPO_ROOT / "gpu" / "aq-gpu-lock")
ENV = {**os.environ, "AQ_LOCK_POLL_SECONDS": "0.1"}


def run(directory, gpus, job, command, **kw):
    return subprocess.Popen([sys.executable, LOCK, "--dir", directory, "run", "--gpus", gpus, "--repo", "r", "--issue", "1",
                             "--job", job, "--", *command], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)


def status(directory):
    out = subprocess.run([sys.executable, LOCK, "--dir", directory, "status", "--json"], capture_output=True, text=True, env=ENV)
    return json.loads(out.stdout)


class GpuLockTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_job_that_needs_a_held_gpu_waits_and_one_that_does_not_runs(self):
        first = run(self.dir, "4,5", "A", [sys.executable, "-c", "import time; print('A'); time.sleep(1.5)"])
        time.sleep(0.5)
        self.assertEqual(sorted(status(self.dir)["held"]), ["4", "5"])
        second = run(self.dir, "5,6", "B", [sys.executable, "-c", "import time; print(time.time())"])
        third = run(self.dir, "0", "C", [sys.executable, "-c", "import time; print(time.time())"])
        out3, _ = third.communicate(timeout=10)
        self.assertEqual(third.returncode, 0)
        self.assertIsNone(second.poll())
        out2, err2 = second.communicate(timeout=20)
        first.communicate(timeout=10)
        self.assertEqual(second.returncode, 0)
        self.assertIn("waiting for GPUs 5,6", err2)
        self.assertGreater(float(out2), float(out3))
        self.assertEqual(status(self.dir), {"held": {}, "queue": []})

    def test_the_queue_is_first_in_first_out_for_the_same_gpu(self):
        holder = run(self.dir, "0", "H", [sys.executable, "-c", "import time; time.sleep(1.2)"])
        time.sleep(0.4)
        order = []
        waiting = []
        for name in "XYZ":
            waiting.append((name, run(self.dir, "0", name, [sys.executable, "-c", f"print({name!r}, __import__('time').time())"])))
            time.sleep(0.2)
        stamps = {}
        for name, proc in waiting:
            out, _ = proc.communicate(timeout=30)
            stamps[name] = float(out.split()[1])
        holder.communicate(timeout=10)
        self.assertLess(stamps["X"], stamps["Y"])
        self.assertLess(stamps["Y"], stamps["Z"])

    def test_the_lock_goes_with_a_killed_job_and_a_dead_ticket_is_purged(self):
        job = run(self.dir, "2", "K", [sys.executable, "-c", "import time; time.sleep(3)"])
        time.sleep(0.5)
        self.assertEqual(list(status(self.dir)["held"]), ["2"])
        job.kill()
        job.communicate()
        self.assertEqual(status(self.dir), {"held": {}, "queue": []})
        queue = os.path.join(self.dir, "queue")
        os.makedirs(queue, exist_ok=True)
        with open(os.path.join(queue, "00000000T000000-000000-r-1-dead.ticket"), "w") as fh:
            json.dump({"repo": "r", "issue": "1", "job": "dead", "pid": 2 ** 22 + 12345, "gpus": [2], "started": time.time()}, fh)
        quick = run(self.dir, "2", "Q", [sys.executable, "-c", "print('ran')"])
        out, _ = quick.communicate(timeout=10)
        self.assertEqual(out.strip(), "ran")

    def test_the_exit_code_of_the_job_comes_back(self):
        proc = run(self.dir, "1", "E", [sys.executable, "-c", "raise SystemExit(7)"])
        proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 7)

    def test_the_tool_prints_its_own_sha256(self):
        import hashlib

        out = subprocess.run([sys.executable, LOCK, "sha256"], capture_output=True, text=True).stdout.strip()
        self.assertEqual(out, hashlib.sha256(open(LOCK, "rb").read()).hexdigest())


if __name__ == "__main__":
    unittest.main()
