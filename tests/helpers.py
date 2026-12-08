"""Shared test helpers: scratch copies of the database and a CLI runner."""

from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from quantlib import yamlio
from quantlib.cli import main
from quantlib.common import REPO_ROOT

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class ScratchRepo(unittest.TestCase):
    """A test case with a private copy of db/ under ``self.root``."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        shutil.copytree(REPO_ROOT / "db", self.root / "db")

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


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()
