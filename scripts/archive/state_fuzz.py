"""Run the sequential stateful write-after-read loop.

Usage:
  python scripts\\state_fuzz.py --config milvus_config_state.json --reset --operations 100
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.backends import resolve_backend
from vdbsmith.statefuzz import StateFuzzer, StateFuzzError


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequential write-after-read state fuzzer")
    parser.add_argument("--vdb", default=None, help="backend runtime name; defaults to the config's vdb")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "milvus_config_state.json"))
    parser.add_argument("--operations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=1, help="parallel writers per round")
    parser.add_argument("--readers", type=int, default=0, help="continuous Strong readers during writes")
    parser.add_argument("--read-mode", choices=("insert", "mixed"), default="insert")
    parser.add_argument("--conflict-every", type=int, default=5, help="same-id conflict round interval; 0 disables")
    parser.add_argument("--compact-every", type=int, default=0, help="compaction round interval; 0 disables")
    parser.add_argument(
        "--consistency",
        choices=("Strong", "Session", "Bounded", "Eventually"),
        default="Strong",
    )
    parser.add_argument("--reset", action="store_true", help="drop and recreate the collection")
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--report", default="output/state-fuzz")
    args = parser.parse_args()

    raw = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    backend_name = args.vdb or raw.get("vdb") or "milvus"
    runtime = resolve_backend(str(backend_name))
    if runtime is None or runtime.state_backend is None:
        parser.error(f"backend {backend_name!r} has no statefuzz backend")
    config = runtime.parse_config(raw)
    backend = runtime.statefuzz_backend(config)
    print(f"target {config.uri} collection={config.collection}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(args.report)
    root.mkdir(parents=True, exist_ok=True)
    fuzzer: StateFuzzer | None = None
    try:
        fuzzer = StateFuzzer(
            backend,
            seed=args.seed,
            operations=args.operations,
            reset=args.reset,
            settle_seconds=args.settle_seconds,
            workers=args.workers,
            consistency=args.consistency,
            conflict_every=args.conflict_every,
            readers=args.readers,
            read_mode=args.read_mode,
            compact_every=args.compact_every,
        )
        report = fuzzer.run()
    except Exception as error:
        failure = {
            "ok": False,
            "error": str(error),
            "error_type": type(error).__name__,
            "seed": args.seed,
            "workers": args.workers,
            "readers": args.readers,
            "read_mode": args.read_mode,
            "consistency": args.consistency,
            "conflict_every": args.conflict_every,
            "compact_every": args.compact_every,
            "checks": getattr(fuzzer, "checks", 0),
            "alive": len(fuzzer.ledger.records) if fuzzer is not None else None,
            "history": getattr(fuzzer, "history", []),
        }
        path = root / f"{stamp}-seed{args.seed}-failed.json"
        path.write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"RESULT: FAIL: {error}", file=sys.stderr)
        print(f"failure report: {path}")
        return 1

    report["ok"] = True
    path = root / f"{stamp}-seed{args.seed}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RESULT: OK checks={report['checks']} operations={report['operations']} alive={report['alive']}")
    print(f"workers={report.get('workers')} readers={report.get('readers')} read_mode={report.get('read_mode')} consistency={report.get('consistency')}")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
