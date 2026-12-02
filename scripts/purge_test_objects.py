"""Drop the leftover ``test_*`` databases and collections an earlier fuzz run created.

VDBFuzz's templates create a database or collection per recorded test and only clean some of them
up, so a campaign leaves a few hundred empty ``test_*`` objects behind. They are harmless on their
own but they change what a later workload sees (a stale collection changes which queries fail
before they reach the engine), which is why a comparison campaign wants them gone.

Two safety properties, because this is destructive:

* **Dry run by default.** The plan -- which database, which collections, how many -- is printed
  first; only ``--yes`` executes it.
* **Order and scope are explicit.** Milvus refuses to drop a non-empty database, so a ``test_*``
  database is emptied (every collection inside it) and then dropped; in any other database only
  collections matching the collection prefix are touched. The configured database and ``default``
  are never dropped.

    python scripts/purge_test_objects.py --config milvus_config_vdbsmith.json
    python scripts/purge_test_objects.py --config milvus_config_vdbsmith.json --check-empty
    python scripts/purge_test_objects.py --config milvus_config_vdbsmith.json --yes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig, MilvusSetupError  # noqa: E402

#: Databases that must never be dropped, whatever the prefix says.
PROTECTED_DATABASES = frozenset({"default"})


def extract_names(payload: dict, *keys: str) -> list[str]:
    """Names from a list answer, tolerating both shapes Milvus has used.

    The REST API has answered ``data: ["a"]`` and ``data: {"collectionNames": ["a"]}`` (and the
    same for ``dbNames``) across versions, so every known key is tried before giving up.
    """
    data = payload.get("data")
    if isinstance(data, list):
        return [str(item) for item in data]
    if isinstance(data, dict):
        for key in keys:
            values = data.get(key)
            if isinstance(values, list):
                return [str(item) for item in values]
    return []


def list_databases(client: MilvusRestClient) -> list[str]:
    try:
        answer = client.post("/v2/vectordb/databases/list", {})
    except MilvusSetupError:
        # A deployment without multi-database support answers an error; the default is all it has.
        return ["default"]
    return extract_names(answer, "dbNames", "databases") or ["default"]


def list_collections(client: MilvusRestClient, database: str) -> list[str]:
    try:
        answer = client.post("/v2/vectordb/collections/list", {"dbName": database})
    except MilvusSetupError as error:
        print(f"   cannot list {database}: {error}")
        return []
    return extract_names(answer, "collectionNames", "collections")


def row_count(client: MilvusRestClient, database: str, collection: str) -> int | None:
    """Rows in a collection, or ``None`` when the probe is not available.

    ``count(*)`` is the count a query can reach, which is what "empty" should mean here; an
    unreadable answer stays unknown rather than being reported as zero.
    """
    try:
        answer = client.post(
            "/v2/vectordb/entities/query",
            {
                "dbName": database,
                "collectionName": collection,
                "filter": "",
                "outputFields": ["count(*)"],
                "limit": 0,
            },
        )
    except MilvusSetupError:
        return None
    data = answer.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        for key, value in data[0].items():
            if key.startswith("count") and isinstance(value, int):
                return value
    return None


def drop_collection(client: MilvusRestClient, database: str, collection: str) -> tuple[bool, str]:
    body = {"dbName": database, "collectionName": collection}
    try:
        client.post("/v2/vectordb/collections/release", dict(body))
    except MilvusSetupError:
        pass  # releasing an unloaded collection is not an error
    try:
        client.post("/v2/vectordb/collections/drop", dict(body))
    except MilvusSetupError as error:
        return False, str(error)
    return True, ""


def drop_database(client: MilvusRestClient, database: str) -> tuple[bool, str]:
    try:
        client.post("/v2/vectordb/databases/drop", {"dbName": database})
    except MilvusSetupError as error:
        return False, str(error)
    return True, ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drop leftover test_* databases and collections")
    parser.add_argument("--config", required=True, help="Milvus setup JSON (connection)")
    parser.add_argument("--db-prefix", default="test_", help="database name prefix (default test_)")
    parser.add_argument("--coll-prefix", default="test_", help="collection name prefix (default test_)")
    parser.add_argument("--check-empty", action="store_true", help="report count(*) per collection before dropping")
    parser.add_argument("--yes", action="store_true", help="execute; without it this is a dry run")
    args = parser.parse_args(argv)

    config = MilvusSetupConfig.from_dict(
        json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    )
    client = MilvusRestClient(config)
    home = config.database

    databases = list_databases(client)
    print(f"databases ({len(databases)}): {', '.join(sorted(databases))}")

    # A database to be dropped: everything inside it goes, because the whole database is residue.
    doomed_databases: list[tuple[str, list[str]]] = []
    # Collections to be dropped inside a database that stays: only the prefixed ones.
    doomed_collections: list[tuple[str, list[str]]] = []

    for database in sorted(databases):
        if database in PROTECTED_DATABASES or database in (home,):
            collections = [name for name in list_collections(client, database) if name.startswith(args.coll_prefix)]
            if collections:
                doomed_collections.append((database, collections))
            continue
        if database.startswith(args.db_prefix):
            doomed_databases.append((database, list_collections(client, database)))
        else:
            collections = [name for name in list_collections(client, database) if name.startswith(args.coll_prefix)]
            if collections:
                doomed_collections.append((database, collections))

    total_collections = sum(len(names) for _, names in doomed_databases) + sum(
        len(names) for _, names in doomed_collections
    )
    print(
        f"plan: {len(doomed_databases)} databases, "
        f"{total_collections} collections "
        f"({sum(len(names) for _, names in doomed_databases)} inside those databases)"
    )
    if not doomed_databases and not doomed_collections:
        print("nothing to do")
        return 0

    for database, names in doomed_databases:
        print(f"  database {database}: {len(names)} collections")
        for name in names:
            note = ""
            if args.check_empty:
                rows = row_count(client, database, name)
                note = "  rows=?" if rows is None else f"  rows={rows}"
            print(f"    - {name}{note}")
    for database, names in doomed_collections:
        print(f"  collections in {database}: {len(names)}")
        for name in names:
            note = ""
            if args.check_empty:
                rows = row_count(client, database, name)
                note = "  rows=?" if rows is None else f"  rows={rows}"
            print(f"    - {name}{note}")

    if not args.yes:
        print(f"dry run: {len(doomed_databases)} databases and {total_collections} collections would be dropped")
        print("re-run with --yes to execute")
        return 0

    failures = 0
    dropped_collections = 0
    for database, names in doomed_databases:
        for name in names:
            ok, message = drop_collection(client, database, name)
            dropped_collections += ok
            if not ok:
                failures += 1
                print(f"  FAILED drop {database}.{name}: {message}")
        ok, message = drop_database(client, database)
        if ok:
            print(f"  dropped database {database} ({len(names)} collections)")
        else:
            failures += 1
            print(f"  FAILED drop database {database}: {message}")

    for database, names in doomed_collections:
        for name in names:
            ok, message = drop_collection(client, database, name)
            dropped_collections += ok
            if ok:
                print(f"  dropped {database}.{name}")
            else:
                failures += 1
                print(f"  FAILED drop {database}.{name}: {message}")

    print(f"done: {dropped_collections} collections, {len(doomed_databases)} databases, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
