#!/usr/bin/env python3
"""Agent_Eval command line. See docs/launching-agent.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evallib.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
