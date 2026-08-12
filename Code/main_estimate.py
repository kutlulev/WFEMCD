#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from replication_runner import main_estimate


DEFAULT_WORKERS = 20


def entry_arguments() -> list[str]:
    arguments = list(sys.argv[1:])
    if not any(item == "--workers" or item.startswith("--workers=") for item in arguments):
        arguments.extend(["--workers", str(DEFAULT_WORKERS)])
    return arguments


if __name__ == "__main__":
    main_estimate(entry_arguments())