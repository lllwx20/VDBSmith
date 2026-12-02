"""Run the baseline test suite without extra dependencies.

Usage:
    python scripts/run_tests.py            # run everything
    python scripts/run_tests.py -v         # verbose
    python scripts/run_tests.py test_engine  # single module (tests/test_engine.py)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
TESTS_DIR = PROJECT_ROOT / "tests"

for path in (str(SRC_DIR), str(TESTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


def main() -> int:
    argv = sys.argv[1:]
    names = [name for name in argv if not name.startswith("-")]
    flags = [name for name in argv if name.startswith("-")]
    verbosity = 2 if any(flag in {"-v", "--verbose"} for flag in flags) else 1

    try:
        import hypothesis  # noqa: F401
    except ModuleNotFoundError:
        print('hypothesis is required by the property tests: pip install -e ".[dev]"', file=sys.stderr)
        return 2

    loader = unittest.TestLoader()
    if names:
        suite = unittest.TestSuite(
            loader.loadTestsFromName(name if name.startswith("test_") else f"test_{name}")
            for name in names
        )
    else:
        suite = loader.discover(str(TESTS_DIR), pattern="test_*.py", top_level_dir=str(TESTS_DIR))

    result = unittest.TextTestRunner(verbosity=verbosity, buffer=False).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
