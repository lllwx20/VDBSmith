"""Lightweight live smoke gate for the Qdrant extension.

It runs the four paths that P2 added, using small counts so the gate stays cheap:

1. base random run (vector / filtered / scalar / hybrid / facet disabled);
2. facet run;
3. lifecycle run;
4. scene run (dense schema, no known grouping-bug path).

Each step writes its normal archive under ``output/qdrant-smoke``. The gate fails if any step reports
a non-zero failed count or a serialization/transport error.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SMOKE_ROOT = PROJECT_ROOT / "output" / "qdrant-smoke"


def _latest_summary(root: Path) -> Path:
    summaries = sorted(root.glob("*/summary.json"), key=lambda path: path.stat().st_mtime)
    if not summaries:
        raise RuntimeError(f"no summary.json under {root}")
    return summaries[-1]


def _run(cli_args: list[str]) -> dict[str, Any]:
    env = dict(os.environ)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    subprocess.run(
        [sys.executable, "-m", "vdbsmith", *cli_args],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=True,
        timeout=300,
    )
    output_dir = Path(cli_args[cli_args.index("--output-dir") + 1])
    summary = json.loads(_latest_summary(output_dir).read_text(encoding="utf-8"))
    return summary


def _ok(summary: dict[str, Any]) -> bool:
    return (
        summary.get("failed", 0) == 0
        and summary.get("serialization_errors", 0) == 0
        and summary.get("transport_errors", 0) == 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Qdrant live smoke gate")
    parser.add_argument("--config", default="qdrant_config.example.json")
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument("--skip-scene", action="store_true")
    args = parser.parse_args()
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)

    steps: list[tuple[str, list[str]]] = [
        (
            "base",
            [
                "--vdb", "qdrant", "--config", args.config, "--profile",
                "--phase", "random", "--count", "200", "--seed", str(args.seed),
                "--hybrid-rate", "0.25", "--send",
                "--output-dir", str(SMOKE_ROOT / "base"),
            ],
        ),
        (
            "facet",
            [
                "--vdb", "qdrant", "--config", args.config, "--profile",
                "--phase", "random", "--count", "40", "--seed", str(args.seed),
                "--facet-rate", "0.5", "--facet-filter-rate", "0.5",
                "--hybrid-rate", "0", "--send",
                "--output-dir", str(SMOKE_ROOT / "facet"),
            ],
        ),
        (
            "lifecycle",
            [
                "--vdb", "qdrant", "--config", args.config,
                "--phase", "random", "--count", "15", "--seed", str(args.seed),
                "--lifecycle-rate", "1.0", "--send",
                "--output-dir", str(SMOKE_ROOT / "lifecycle"),
            ],
        ),
    ]
    if not args.skip_scene:
        scene_config = SMOKE_ROOT / "scene.json"
        scene_config.write_text(
            json.dumps(
                {
                    "vdb": "qdrant",
                    "config": args.config,
                    "phase": "random",
                    "count": 10,
                    "seed": args.seed,
                    "send": True,
                    "scene": {"schema_variant": "dense", "rows": 50},
                    "group_rate": 0,
                    "hybrid_rate": 0,
                    "facet_rate": 0,
                    "negative_rate": 0,
                    "output_dir": str(SMOKE_ROOT / "scene"),
                }
            ),
            encoding="utf-8",
        )
        steps.append(
            (
                "scene",
                [
                    "--run-config",
                    str(scene_config),
                    "--output-dir",
                    str(SMOKE_ROOT / "scene"),
                ],
            )
        )

    results = []
    failed = False
    for name, cli_args in steps:
        summary = _run(cli_args)
        ok = _ok(summary)
        results.append(
            {
                "step": name,
                "ok": ok,
                "count": summary.get("count"),
                "failed": summary.get("failed"),
                "serialization_errors": summary.get("serialization_errors"),
                "transport_errors": summary.get("transport_errors"),
                "generation_counts": summary.get("generation_counts"),
                "http_status_counts": summary.get("http_status_counts"),
            }
        )
        print(
            f"{'OK  ' if ok else 'FAIL'} {name}: count={summary.get('count')} "
            f"failed={summary.get('failed')} "
            f"fresh={(summary.get('generation_counts') or {}).get('fresh', 0)} "
            f"mutated={(summary.get('generation_counts') or {}).get('mutation', 0)}"
        )
        failed = failed or not ok

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = SMOKE_ROOT / f"{stamp}-gate.json"
    report.write_text(json.dumps({"ok": not failed, "steps": results}, indent=2), encoding="utf-8")
    print(f"report: {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
