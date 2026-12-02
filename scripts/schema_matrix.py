"""Run the schema/data-distribution matrix through the backend runtime registry.

Usage:
  python scripts\\schema_matrix.py --vdb milvus --config milvus_config_state.json --variant all
  python scripts\\schema_matrix.py --vdb qdrant --config qdrant_config.example.json --variant all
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
from vdbsmith.schema_matrix import VARIANTS


def main() -> int:
    parser = argparse.ArgumentParser(description="Schema/data-distribution matrix")
    parser.add_argument("--vdb", default=None, help="backend runtime name; defaults to the config's vdb")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "milvus_config_state.json"))
    parser.add_argument("--variant", default="all", choices=("all", *VARIANTS))
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--keep", action="store_true", help="keep the matrix collections for inspection")
    parser.add_argument("--report", default="output/schema-matrix")
    args = parser.parse_args()

    document = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    backend = args.vdb or document.get("vdb") or "milvus"
    runtime = resolve_backend(str(backend))
    if runtime is None or runtime.schema_matrix is None:
        parser.error(f"backend {backend!r} has no schema matrix")
    config = runtime.parse_config(document)
    names = list(VARIANTS) if args.variant == "all" else [args.variant]
    matrix = runtime.matrix(config, dimension=args.dimension)
    results = []
    failed = False
    for name in names:
        try:
            result = matrix.run_variant(VARIANTS[name], keep=args.keep)
            results.append(result)
            status = "OK" if not result["problems"] else "FAIL"
            print(
                f"{status} {name}: rows={result['rows']} count={result['count']} "
                f"limit1={result['limit_one']} offset={result['offset_rows']} "
                f"filtered={result['filtered_count']} null={result['null_count']} "
                f"search={result['search_rows']}"
            )
            if result["problems"]:
                print(f"  problems: {result['problems']}", file=sys.stderr)
                failed = True
        except Exception as error:
            print(f"FAIL {name}: {error}", file=sys.stderr)
            failed = True

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(args.report)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{stamp}-matrix.json"
    path.write_text(
        json.dumps({"vdb": backend, "ok": not failed, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"report: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
