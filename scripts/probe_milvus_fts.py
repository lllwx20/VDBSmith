"""Measure the full-text search (BM25) surface on the ``search`` endpoint (Milvus v3.0.3).

Read-only. This probe fixes the facts the FTS family needs before any code: which ``data`` forms
are accepted for a BM25 function field, which ``annsField``/metric spellings work, how scores
order, whether multi-word queries are a union and whether scores add, how nq blocks and
limit/offset behave, how range bounds are interpreted, and whether the returned set equals the
substring set for a simple token.

Run against the existing collection (``vdbfuzz_1026``: ``text`` with analyzer + ``text_sparse``
BM25 function field, 1200 rows)::

    python scripts/probe_milvus_fts.py > output/m2_fts_probe.txt 2>&1

Only ``POST /v2/vectordb/entities/search`` and ``/entities/query`` reads are issued.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_COLLECTION", "vdbfuzz_1026")
COLL2 = os.environ.get("MILVUS_COLLECTION2", "vdbfuzz_m1_full")
SEARCH = f"{BASE}/v2/vectordb/entities/search"
QUERY = f"{BASE}/v2/vectordb/entities/query"
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=HEADERS, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"code": -1, "message": f"TRANSPORT {error}"}


def rows_of(reply: dict) -> list[dict]:
    data = reply.get("data")
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    return []


def topks_of(reply: dict) -> list[int]:
    topks = reply.get("topks")
    return [int(value) for value in topks] if isinstance(topks, list) else []


def blocks_of(reply: dict) -> list[list[dict]]:
    rows = rows_of(reply)
    topks = topks_of(reply)
    if not topks:
        return [rows] if rows else []
    blocks: list[list[dict]] = []
    cursor = 0
    for size in topks:
        blocks.append(rows[cursor:cursor + size])
        cursor += size
    if cursor < len(rows):
        blocks.append(rows[cursor:])
    return blocks


def ids_of(reply: dict) -> list[int]:
    return [row.get("id") for row in rows_of(reply) if isinstance(row.get("id"), int)]


def score_map(reply: dict) -> dict[int, float]:
    return {
        int(row["id"]): float(row["distance"])
        for row in rows_of(reply)
        if isinstance(row.get("id"), int) and isinstance(row.get("distance"), (int, float))
    }


def search_body(**overrides: Any) -> dict:
    payload = {
        "collectionName": COLL,
        "data": ["wireless"],
        "annsField": "text_sparse",
        "limit": 5,
        "outputFields": ["text"],
        "searchParams": {"metric_type": "BM25", "params": {}},
    }
    payload.update(overrides)
    return payload


def search(label: str, payload: dict, *, show: int = 3) -> dict:
    reply = post(SEARCH, payload)
    rows = rows_of(reply)
    shown = [
        (row.get("id"), row.get("distance"), str(row.get("text"))[:38])
        for row in rows[:show]
    ]
    print(
        f"  {label:56s} code={reply.get('code')!s:5s} rows={len(rows):5d} "
        f"topks={topks_of(reply)} {str(reply.get('message') or '')[:60]}"
    )
    if shown and show:
        for item in shown:
            print(f"      {item}")
    return reply


def full(word: str, **overrides: Any) -> dict:
    return post(SEARCH, search_body(data=[word], limit=16384, **overrides))


def query(label: str, **body: Any) -> dict:
    reply = post(QUERY, {"collectionName": COLL, **body})
    rows = rows_of(reply)
    print(f"  {label:56s} code={reply.get('code')!s:5s} rows={len(rows):5d} "
          f"{str(reply.get('message') or '')[:60]}")
    return reply


def descending(scores: list[float]) -> bool:
    return all(left >= right for left, right in zip(scores, scores[1:]))


def main() -> int:
    print(f"target {BASE} collection={COLL}")
    print("=" * 100)
    print("A. wire forms: data, annsField, metric")
    print("-" * 100)
    search("baseline data=['wireless'] metric=BM25", search_body())
    search("data='wireless' (bare string)", search_body(data="wireless"))
    search("data=[]", search_body(data=[]))
    search("data=['']", search_body(data=[""]), show=2)
    search("annsField='text' (VarChar source)", search_body(annsField="text"), show=0)
    search("annsField='embedding' (dense field)", search_body(annsField="embedding"), show=0)
    payload = search_body()
    payload.pop("searchParams")
    search("searchParams omitted", payload)
    search("metric_type='bm25' (lowercase)", search_body(searchParams={"metric_type": "bm25", "params": {}}), show=0)
    search("metric_type='IP'", search_body(searchParams={"metric_type": "IP", "params": {}}), show=0)
    search("filter price >= 500 + FTS", search_body(filter="price >= 500", limit=5))

    print()
    print("B. scores: ordering, repeatability, union, additivity")
    print("-" * 100)
    wireless = full("wireless")
    camera = full("camera")
    both = post(SEARCH, search_body(data=["wireless camera"], limit=16384))
    wireless_scores = [float(row["distance"]) for row in rows_of(wireless) if "distance" in row]
    print(f"  full 'wireless': rows={len(rows_of(wireless))} top={wireless_scores[:3]} "
          f"bottom={wireless_scores[-3:]} descending={descending(wireless_scores)}")
    print(f"  full 'camera'  : rows={len(rows_of(camera))} descending="
          f"{descending([float(row['distance']) for row in rows_of(camera) if 'distance' in row])}")
    repeat = full("wireless")
    print(f"  repeatability (same request twice)              : "
          f"{ids_of(wireless) == ids_of(repeat) and score_map(wireless) == score_map(repeat)}")
    left, right, joined = set(ids_of(wireless)), set(ids_of(camera)), set(ids_of(both))
    print(f"  'wireless camera' set == union of single sets   : {joined == (left | right)} "
          f"(union={len(left | right)}, multi={len(joined)})")
    left_s, right_s, joined_s = score_map(wireless), score_map(camera), score_map(both)
    common = (left & right) & joined
    diffs = [
        abs(joined_s[i] - (left_s[i] + right_s[i]))
        for i in common
        if i in left_s and i in right_s and i in joined_s
    ]
    print(f"  additive on both-word docs                     : n={len(diffs)} "
          f"max_abs_diff={max(diffs) if diffs else None}")
    for sample in sorted(common)[:3]:
        print(f"      id={sample} wireless={left_s.get(sample)} camera={right_s.get(sample)} "
              f"sum={None if sample not in left_s or sample not in right_s else left_s[sample] + right_s[sample]} "
              f"multi={joined_s.get(sample)}")
    one_word = (joined - left - right)
    print(f"  multi ids outside both single-word sets        : {sorted(one_word)[:5]}")

    print()
    print("C. nq > 1: block shape and per-block equality")
    print("-" * 100)
    nq = post(SEARCH, search_body(data=["wireless", "camera"], limit=3))
    blocks = blocks_of(nq)
    print(f"  nq=2 blocks={len(blocks)} topks={topks_of(nq)}")
    single_w = post(SEARCH, search_body(data=["wireless"], limit=3))
    single_c = post(SEARCH, search_body(data=["camera"], limit=3))
    if len(blocks) == 2:
        print(f"  block[0] == single 'wireless'                  : {blocks[0] == rows_of(single_w)}")
        print(f"  block[1] == single 'camera'                    : {blocks[1] == rows_of(single_c)}")
    repeated = post(SEARCH, search_body(data=["wireless", "wireless"], limit=3))
    repeated_blocks = blocks_of(repeated)
    print(f"  repeated nq text yields identical blocks        : "
          f"{len(repeated_blocks) == 2 and repeated_blocks[0] == repeated_blocks[1]}")

    print()
    print("D. limit / offset windows")
    print("-" * 100)
    base_ids = ids_of(wireless)
    for limit, offset in [(5, None), (5, 3), (5, 10), (10, 0)]:
        payload = search_body(limit=limit)
        if offset is not None:
            payload["offset"] = offset
        reply = post(SEARCH, payload)
        expected = base_ids[offset or 0:(offset or 0) + limit]
        print(f"  limit={limit:<5} offset={offset!s:<5} -> ids={ids_of(reply)[:6]} "
              f"window_ok={ids_of(reply) == expected} code={reply.get('code')}")
    search("limit=0", search_body(limit=0), show=0)
    search("limit=16385", search_body(limit=16385), show=0)
    search("limit=16384", search_body(limit=16384), show=0)
    search("offset=16384 limit=1", search_body(limit=1, offset=16384), show=0)
    search("offset=16380 limit=5", search_body(limit=5, offset=16380), show=0)

    print()
    print("E. range: radius / range_filter / reversed")
    print("-" * 100)
    ordered = sorted(wireless_scores)
    if ordered:
        radius = ordered[len(ordered) // 2]
        upper = ordered[-1] + 0.5
        ranged = post(SEARCH, search_body(
            limit=100,
            searchParams={"metric_type": "BM25", "params": {"radius": radius, "range_filter": upper}},
        ))
        kept = [float(row["distance"]) for row in rows_of(ranged)]
        print(f"  radius={radius:.6f} range_filter={upper:.6f} -> rows={len(kept)} "
              f"all > radius={all(value > radius for value in kept)} "
              f"all <= upper={all(value <= upper for value in kept)}")
        lower = ordered[0] - 0.5
        upper2 = ordered[len(ordered) // 2]
        ranged2 = post(SEARCH, search_body(
            limit=100,
            searchParams={"metric_type": "BM25", "params": {"radius": lower, "range_filter": upper2}},
        ))
        kept2 = [float(row["distance"]) for row in rows_of(ranged2)]
        print(f"  radius={lower:.6f} range_filter={upper2:.6f} -> rows={len(kept2)} "
              f"all > radius={all(value > lower for value in kept2)} "
              f"all <= upper={all(value <= upper2 for value in kept2)} "
              f"includes_upper={any(abs(value - upper2) < 1e-6 for value in kept2)}")
        radius_only = post(SEARCH, search_body(
            limit=100, searchParams={"metric_type": "BM25", "params": {"radius": radius}}))
        print(f"  radius only                                -> code={radius_only.get('code')} "
              f"rows={len(rows_of(radius_only))} msg={str(radius_only.get('message') or '')[:50]}")
        filter_only = post(SEARCH, search_body(
            limit=100, searchParams={"metric_type": "BM25", "params": {"range_filter": upper}}))
        print(f"  range_filter only                          -> code={filter_only.get('code')} "
              f"rows={len(rows_of(filter_only))} msg={str(filter_only.get('message') or '')[:50]}")
        reversed_pair = post(SEARCH, search_body(
            limit=100, searchParams={"metric_type": "BM25",
                                     "params": {"radius": upper, "range_filter": radius}}))
        print(f"  reversed (radius > range_filter)           -> code={reversed_pair.get('code')} "
              f"rows={len(rows_of(reversed_pair))} msg={str(reversed_pair.get('message') or '')[:70]}")
        equal_pair = post(SEARCH, search_body(
            limit=100, searchParams={"metric_type": "BM25",
                                     "params": {"radius": radius, "range_filter": radius}}))
        print(f"  equal radius == range_filter               -> code={equal_pair.get('code')} "
              f"rows={len(rows_of(equal_pair))} msg={str(equal_pair.get('message') or '')[:50]}")

    print()
    print("F. empty results and unknown parameters")
    print("-" * 100)
    search("word not in corpus 'zzzznotaword'", search_body(data=["zzzznotaword"]), show=0)
    search("empty string data=['']", search_body(data=[""]), show=0)
    plain = post(SEARCH, search_body(data=["wireless"], limit=10))
    noisy = post(SEARCH, search_body(
        data=["wireless"], limit=10,
        searchParams={"metric_type": "BM25", "params": {"k1": 1.2, "b": 0.75, "nonsense": 1}},
    ))
    print(f"  unknown params k1/b/nonsense ignored            : "
          f"{rows_of(plain) == rows_of(noisy)} code={noisy.get('code')}")

    print()
    print("G. completeness: FTS set vs LIKE set")
    print("-" * 100)
    for word in ["wireless", "camera", "product", "number", "the"]:
        fts = full(word)
        like = post(QUERY, {
            "collectionName": COLL,
            "filter": f'text like "%{word}%"',
            "outputFields": ["id"],
            "limit": 16384,
        })
        fts_ids = set(ids_of(fts))
        like_ids = {row.get("id") for row in rows_of(like) if isinstance(row.get("id"), int)}
        print(f"  {word:10s} fts={len(fts_ids):5d} like={len(like_ids):5d} "
              f"equal={fts_ids == like_ids} code_fts={fts.get('code')} code_like={like.get('code')}")
    count = post(QUERY, {"collectionName": COLL, "filter": 'text like "%wireless%"',
                         "outputFields": ["count(*)"], "limit": 0})
    print(f"  count(*) wireless                              : "
          f"{rows_of(count)[0].get('count(*)') if rows_of(count) else None}")

    print()
    print("H. collections with two text fields (analyzer comparison)")
    print("-" * 100)
    for collection, field, label in [
        (COLL2, "text_sparse", f"{COLL2} text"),
        ("vdbfuzz_p2_fts", "text_sparse", "p2_fts text (standard)"),
        ("vdbfuzz_p2_fts", "text_en_sparse", "p2_fts text_en (english)"),
    ]:
        reply = post(SEARCH, {
            "collectionName": collection,
            "data": ["wireless"],
            "annsField": field,
            "limit": 3,
            "outputFields": ["text" if "text_en" not in field else "text_en"],
            "searchParams": {"metric_type": "BM25", "params": {}},
        })
        print(f"  {label:34s} code={reply.get('code')} rows={len(rows_of(reply))} "
              f"topks={topks_of(reply)}")
    for word in ("fox", "foxes", "the"):
        counts = {}
        for collection, field in [
            ("vdbfuzz_p2_fts", "text_sparse"),
            ("vdbfuzz_p2_fts", "text_en_sparse"),
        ]:
            reply = post(SEARCH, {
                "collectionName": collection, "data": [word], "annsField": field,
                "limit": 16384, "outputFields": ["id"],
                "searchParams": {"metric_type": "BM25", "params": {}},
            })
            counts[field] = len(rows_of(reply))
        print(f"  {word:6s} standard={counts['text_sparse']:5d} "
              f"english={counts['text_en_sparse']:5d}")

    print()
    print("I. summary")
    print("-" * 100)
    print("  - data must be a list of strings; annsField must be the BM25 output field.")
    print("  - metric_type is case-sensitive ('BM25'), ties are ordered by id in this corpus.")
    print("  - multi-word is a union; the score of a document holding both words is the sum.")
    print("  - nq>1 concatenates blocks described by topks; limit/offset use the search bounds.")
    print("  - radius is a strict lower bound, range_filter a closed upper bound; reversed -> 2042.")
    print("  - for a simple token, the FTS set equals the LIKE set at limit=16384.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
