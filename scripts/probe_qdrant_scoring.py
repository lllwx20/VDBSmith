"""Probe Qdrant score thresholds and search-parameter boundaries."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.qdrant_probes import run_scoring_probe
from vdbsmith.qdrant_setup import QdrantSetupConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Qdrant scoring probe")
    parser.add_argument("--config", default="qdrant_config.example.json")
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    document = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8-sig"))
    config = QdrantSetupConfig.from_dict(document)
    if args.target:
        config = replace(config, uri=args.target.rstrip("/"))
    report = run_scoring_probe(config)
    for case in report["cases"]:
        print(
            f"{'OK  ' if case['ok'] else 'FAIL'} {case['name']:28s} "
            f"status={case['status']} expected_ids={case['expected_ids']} "
            f"actual={case['actual']} {case['error']}"
        )
    print(f"{report['case_count'] - report['failed']}/{report['case_count']} OK")
    output = PROJECT_ROOT / "output" / "qdrant_scoring.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report:", output)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
