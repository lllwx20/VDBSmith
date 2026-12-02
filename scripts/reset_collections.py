"""Drop every collection that is not part of the fixed starting state S0.

Why this exists: coverage measured against a dirty target is not reproducible. We observed the
same workload report 15.3% on one campaign and 16.9% on the next, and the difference traced back
to which collections happened to be present -- a stale collection changes which queries fail
before they ever reach the engine. A comparison campaign therefore needs one named starting
state, restored before every round.

The starting state is an allowlist: everything else on the server is dropped. The default is a
dry run, so a mistyped allowlist prints the plan instead of destroying data; pass ``--yes`` to
execute.

    python scripts/reset_collections.py --config milvus_config_m4.json --keep vdbfuzz_m4
    python scripts/reset_collections.py --config milvus_config_m4.json --keep vdbfuzz_m4 --yes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError  # noqa: E402


def collection_names(payload: dict) -> list[str]:
    """Names from a ``collections/list`` answer, whatever shape the server uses.

    Milvus has answered both ``data: ["a", "b"]`` and ``data: {"collectionNames": ["a"]}`` across
    versions, so both are accepted instead of pinning one.
    """
    data = payload.get("data")
    if isinstance(data, list):
        return [str(name) for name in data]
    if isinstance(data, dict):
        for key in ("collectionNames", "collections"):
            names = data.get(key)
            if isinstance(names, list):
                return [str(name) for name in names]
    return []


def drop(client: MilvusRestClient, database: str, name: str) -> tuple[bool, str]:
    """Release then drop one collection.

    A loaded collection cannot be dropped, and releasing an unloaded one is not an error, so the
    release is attempted and its answer ignored: only the drop's outcome is reported.
    """
    body = {"dbName": database, "collectionName": name}
    try:
        client.post("/v2/vectordb/collections/release", dict(body))
    except (MilvusSetupError, OSError):
        pass
    try:
        answer = client.post("/v2/vectordb/collections/drop", dict(body))
    except (MilvusSetupError, OSError) as error:
        return False, str(error)
    code = answer.get("code")
    if code in (0, "0", None):
        return True, ""
    return False, str(answer.get("message") or answer)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore the fixed starting collection state (S0)")
    parser.add_argument("--config", required=True, help="Milvus setup JSON (connection + collection)")
    parser.add_argument(
        "--keep",
        action="append",
        default=[],
        help="collection to keep; repeat for several (the S0 allowlist)",
    )
    parser.add_argument(
        "--keep-prefix",
        action="append",
        default=[],
        help="keep every collection whose name starts with this prefix; repeatable",
    )
    parser.add_argument("--yes", action="store_true", help="actually drop; without it this is a dry run")
    args = parser.parse_args(argv)

    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)

    listing = client.post("/v2/vectordb/collections/list", {"dbName": config.database})
    names = collection_names(listing)
    if not names:
        print(f"no collections listed (answer: {json.dumps(listing, ensure_ascii=False)[:300]})")
        return 0

    keep = set(args.keep) | {name for name in names if any(name.startswith(p) for p in args.keep_prefix)}
    doomed = [name for name in names if name not in keep]

    print(f"database {config.database}: {len(names)} collections, keeping {sorted(keep) or '(none)'}")
    if not doomed:
        print("already at S0")
        return 0

    failed = 0
    for name in doomed:
        if not args.yes:
            print(f"  would drop {name}")
            continue
        ok, message = drop(client, config.database, name)
        print(f"  {'dropped' if ok else 'FAILED '} {name}{'' if ok else ': ' + message}")
        if not ok:
            failed += 1

    if not args.yes:
        print(f"dry run: {len(doomed)} would be dropped (re-run with --yes)")
        return 0
    print(f"dropped {len(doomed) - failed}/{len(doomed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
