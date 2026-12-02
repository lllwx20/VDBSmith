"""Probe Qdrant filter semantics against the shared hand-built truth table.

The suite itself lives in :mod:`vdbsmith.qdrant_probes` so ``--feature-probes`` and this
standalone script run exactly the same cases.

Run:

    python scripts/probe_qdrant_filter_truth.py
    python scripts/probe_qdrant_filter_truth.py --config qdrant_config.example.json
    python scripts/probe_qdrant_filter_truth.py --target http://127.0.0.1:6333

Output: ``output/qdrant_filter_truth.json`` plus a readable table.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.qdrant_probes import run_filter_truth
from vdbsmith.qdrant_setup import QdrantSetupConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Qdrant filter truth table")
    parser.add_argument("--config", default="qdrant_config.example.json")
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    document = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8-sig"))
    config = QdrantSetupConfig.from_dict(document)
    if args.target:
        config = replace(config, uri=args.target.rstrip("/"))

    report = run_filter_truth(config)
    print("suite", report["suite"], "collection", report["collection"])
    if report["error"]:
        print("error", report["error"])
    for case in report["cases"]:
        status = "OK  " if case["ok"] else "FAIL"
        print(
            f"{status} {case['name']:28s} "
            f"expected={case['expected']} actual={case['actual']} {case['error']}"
        )
    print(f"{report['case_count'] - report['failed']}/{report['case_count']} OK "
          f"in {report['elapsed_ms']} ms")

    output = PROJECT_ROOT / "output" / "qdrant_filter_truth.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report:", output)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
