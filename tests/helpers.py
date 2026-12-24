"""Shared helpers for tests."""

from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from evallib import yamlio
from evallib.cli import main
from evallib.common import REPO_ROOT

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SKELETON = ("db", "infra", "intake", "gpu")


class ScratchRepo(unittest.TestCase):
    """A test case with a private copy of the data directories under ``self.root``."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for name in SKELETON:
            shutil.copytree(REPO_ROOT / name, self.root / name)

    def tearDown(self) -> None:
        self._tmp.cleanup()
        super().tearDown()

    def write_yaml(self, rel: str, data) -> Path:
        path = self.root / rel
        yamlio.write(path, data)
        return path

    def edit_yaml(self, rel: str, change) -> None:
        path = self.root / rel
        data = yamlio.load(path)
        change(data)
        yamlio.write(path, data)


def run_cli(*argv: str, root: Path | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    args = (["--root", str(root)] if root else []) + list(argv)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(args)
    return code, out.getvalue(), err.getvalue()
