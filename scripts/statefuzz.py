"""Run the stateful write/read loop through the backend runtime registry.

Examples:
  python scripts\\statefuzz.py --vdb qdrant --config qdrant_config.state.json --reset --operations 30
  python scripts\\statefuzz.py --vdb milvus --config milvus_config_state.json --reset --operations 30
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
    parser = argparse.ArgumentParser(description="Stateful write/read fuzz loop")
    parser.add_argument("--vdb", default=None, help="backend runtime name; defaults to the config's vdb")
    parser.add_argument("--config", required=True)
    parser.add_argument("--operations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--consistency", default="Strong", choices=("Strong", "Session", "Bounded", "Eventually"))
    parser.add_argument("--conflict-every", type=int, default=5)
    parser.add_argument("--readers", type=int, default=0)
    parser.add_argument("--read-mode", default="insert", choices=("insert", "mixed"))
    parser.add_argument("--compact-every", type=int, default=0)
    parser.add_argument("--report", default="output/statefuzz")
    args = parser.parse_args()

    document = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    name = args.vdb or document.get("vdb") or "milvus"
    runtime = resolve_backend(str(name))
    if runtime is None or runtime.state_backend is None:
        parser.error(f"backend {name!r} has no statefuzz backend")
    config = runtime.parse_config(document)
    backend = runtime.statefuzz_backend(config)
    fuzzer = StateFuzzer(
        backend,
        seed=args.seed,
        operations=args.operations,
        reset=args.reset,
        settle_seconds=args.settle,
        workers=args.workers,
        consistency=args.consistency,
        conflict_every=args.conflict_every,
        readers=args.readers,
        read_mode=args.read_mode,
        compact_every=args.compact_every,
    )
    try:
        result = fuzzer.run()
    except StateFuzzError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(args.report)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{stamp}-{name}.json"
    path.write_text(
        json.dumps({"vdb": name, "result": result}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"OK {name}: operations={result['operations']} checks={result['checks']} "
        f"alive={result['alive']} warnings={len(result.get('stats_warnings', []))}"
    )
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
