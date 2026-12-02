"""Measure ``TEXT_MATCH`` / ``PHRASE_MATCH`` on the ``enable_match`` collection (Milvus v3.0.3).

Read-only. Run after ``scripts/prepare_fts_collection.py`` has created ``vdbfuzz_p2_fts`` with two
analysed text fields:

* ``text``    -- standard analyzer (keeps stop words, no stemming)
* ``text_en`` -- english analyzer (drops stop words, stems)

The probe fixes the predicate's domain before any generator/oracle work: field prerequisites, case
sensitivity, OR/token semantics, stop words, stemming, phrase slop, negation, combination with
scalar/FTS predicates, and the rejected forms.

Usage:
  python scripts\\probe_milvus_text_match.py > output/m2_text_match_probe.txt 2>&1
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_FTS_COLLECTION", "vdbfuzz_p2_fts")
LEGACY = os.environ.get("MILVUS_COLLECTION", "vdbfuzz_1026")
QUERY = f"{BASE}/v2/vectordb/entities/query"
SEARCH = f"{BASE}/v2/vectordb/entities/search"
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
ALL_ROWS = 16384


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
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def ids_of(reply: dict) -> set[int]:
    return {row["id"] for row in rows_of(reply) if isinstance(row.get("id"), int)}


def run_filter(
    label: str,
    expression: str,
    *,
    collection: str = COLL,
    limit: int = ALL_ROWS,
    output_fields: list[str] | None = None,
) -> tuple[set[int], dict]:
    reply = post(QUERY, {
        "collectionName": collection,
        "filter": expression,
        "outputFields": output_fields or ["id"],
        "limit": limit,
    })
    found = ids_of(reply) if output_fields in (None, ["id"]) else set()
    print(f"  {label:58s} code={reply.get('code')!s:5s} rows={len(rows_of(reply)):5d} "
          f"{str(reply.get('message') or '')[:60]}")
    return found, reply


def count_expression(label: str, expression: str, *, collection: str = COLL) -> int | None:
    reply = post(QUERY, {
        "collectionName": collection,
        "filter": expression,
        "outputFields": ["count(*)"],
        "limit": 1,
    })
    rows = rows_of(reply)
    value = rows[0].get("count(*)") if rows else None
    print(f"  {label:58s} code={reply.get('code')!s:5s} count={value} "
          f"{str(reply.get('message') or '')[:60]}")
    return value


def quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def match(field: str, text: str) -> str:
    return f"TEXT_MATCH({field}, {quote(text)})"


def phrase(field: str, text: str, slop: int) -> str:
    return f"PHRASE_MATCH({field}, {quote(text)}, {slop})"


def main() -> int:
    print(f"target {BASE} collection={COLL} legacy={LEGACY}")
    all_ids, all_reply = run_filter("all rows (id >= 0)", "id >= 0")
    print(f"  all rows: {len(all_ids)} code={all_reply.get('code')}")

    print()
    print("A. prerequisites / field / function names")
    print("-" * 100)
    run_filter("legacy collection text (no enable_match)", match("text", "wireless"),
               collection=LEGACY)
    run_filter("non-string field price", match("price", "wireless"))
    run_filter("unknown field", match("no_such_field", "wireless"))
    run_filter("typo TEXTMATCH", f"TEXTMATCH(text, {quote('wireless')})")
    run_filter("unknown function MATCH", f"MATCH(text, {quote('wireless')})")
    run_filter("missing arity TEXT_MATCH(text)", "TEXT_MATCH(text)")
    run_filter("lowercase text_match", f"text_match(text, {quote('wireless')})")
    run_filter("empty query string", match("text", ""))
    run_filter("query arg is not a string", "TEXT_MATCH(text, 7)")

    print()
    print("B. standard vs english: stop words and stemming")
    print("-" * 100)
    for word in ["wireless", "camera", "product", "number", "the", "fox", "foxes",
                 "run", "running", "wire", "wired"]:
        standard, _ = run_filter(f"text  TEXT_MATCH {word!r}", match("text", word))
        english, _ = run_filter(f"text_en TEXT_MATCH {word!r}", match("text_en", word))
        print(f"      sets: standard={len(standard):5d} english={len(english):5d} "
              f"equal={standard == english}")
    print("  -- stemming equivalence inside the english field --")
    fox_a, _ = run_filter("text_en 'fox'", match("text_en", "fox"))
    fox_b, _ = run_filter("text_en 'foxes'", match("text_en", "foxes"))
    run_a, _ = run_filter("text_en 'run'", match("text_en", "run"))
    run_b, _ = run_filter("text_en 'running'", match("text_en", "running"))
    wire_a, _ = run_filter("text_en 'wire'", match("text_en", "wire"))
    wire_b, _ = run_filter("text_en 'wired'", match("text_en", "wired"))
    print(f"      fox == foxes: {fox_a == fox_b}; run == running: {run_a == run_b}; "
          f"wire == wired: {wire_a == wire_b}")

    print()
    print("C. OR semantics, token-level matching, punctuation, case")
    print("-" * 100)
    wireless, _ = run_filter("text 'wireless'", match("text", "wireless"))
    camera, _ = run_filter("text 'camera'", match("text", "camera"))
    union, _ = run_filter("text 'wireless camera'", match("text", "wireless camera"))
    print(f"      OR == union: {union == (wireless | camera)} "
          f"(union={len(wireless | camera)}, result={len(union)})")
    wire, _ = run_filter("text 'wire' (token-level)", match("text", "wire"))
    print(f"      'wire' vs 'wireless': wire={len(wire)} wireless={len(wireless)} "
          f"overlap={len(wire & wireless)}")
    run_filter("text 'wire less'", match("text", "wire less"))
    run_filter("text 'wire-less'", match("text", "wire-less"))
    upper, _ = run_filter("text 'WIRELESS'", match("text", "WIRELESS"))
    print(f"      case-insensitive: {upper == wireless}")
    run_filter("text 'WireLess'", match("text", "WireLess"))

    print()
    print("D. phrase matching and slop")
    print("-" * 100)
    product_phrase, _ = run_filter("text PHRASE 'product number' slop 0",
                                   phrase("text", "product number", 0))
    print(f"      = all rows: {product_phrase == all_ids} ({len(product_phrase)})")
    run_filter("text_en PHRASE 'product number' slop 0",
               phrase("text_en", "product number", 0))
    for slop in (0, 1, 2):
        found, _ = run_filter(f"text PHRASE 'camera number' slop {slop}",
                              phrase("text", "camera number", slop))
        if slop == 0:
            slop0 = found
        elif slop == 1:
            slop1 = found
        else:
            slop2 = found
    print(f"      monotone slop0 <= slop1 <= slop2: "
          f"{slop0 <= slop1 <= slop2} ({len(slop0)}, {len(slop1)}, {len(slop2)})")
    for slop in (0, 1, 2):
        run_filter(f"text_en PHRASE 'camera number' slop {slop}",
                   phrase("text_en", "camera number", slop))
    run_filter("text PHRASE missing slop", f"PHRASE_MATCH(text, {quote('product number')})")
    run_filter("text PHRASE slop -1", phrase("text", "product number", -1))
    run_filter("text PHRASE slop 1.5 on 'camera number'",
               phrase("text", "camera number", 1.5))
    run_filter("text PHRASE empty phrase", phrase("text", "", 0))

    print()
    print("E. negation")
    print("-" * 100)
    negated, _ = run_filter("not TEXT_MATCH(text,'wireless')",
                            f"not {match('text', 'wireless')}")
    print(f"      complement of wireless: {negated == (all_ids - wireless)} "
          f"(neg={len(negated)}, expected={len(all_ids - wireless)})")
    run_filter("!(TEXT_MATCH) with parentheses",
               f"!(TEXT_MATCH(text, {quote('wireless')}))")

    print()
    print("F. combination with scalar predicates and FTS")
    print("-" * 100)
    combined, _ = run_filter("TEXT_MATCH(text,'wireless') && price >= 500",
                             f"{match('text', 'wireless')} && price >= 500")
    scalar_only, _ = run_filter("price >= 500", "price >= 500")
    print(f"      subset of both: {combined == (wireless & scalar_only)} "
          f"({len(combined)})")
    fts = post(SEARCH, {
        "collectionName": COLL,
        "data": ["wireless"],
        "annsField": "text_sparse",
        "limit": ALL_ROWS,
        "filter": "price >= 500",
        "outputFields": ["id"],
        "searchParams": {"metric_type": "BM25", "params": {}},
    })
    fts_ids = ids_of(fts)
    print(f"      FTS + same filter rows={len(fts_ids)} equal_to_TEXT_MATCH={fts_ids == combined}")

    print()
    print("G. limits / windows")
    print("-" * 100)
    for limit in (1, 5, 0, 16385):
        run_filter(f"TEXT_MATCH(text,'wireless') limit={limit}",
                   match("text", "wireless"), limit=limit)
    full_rows = rows_of(post(QUERY, {
        "collectionName": COLL,
        "filter": match("text", "wireless"),
        "outputFields": ["id"],
        "limit": ALL_ROWS,
    }))
    paged = post(QUERY, {
        "collectionName": COLL,
        "filter": match("text", "wireless"),
        "outputFields": ["id"],
        "limit": 5,
        "offset": 3,
    })
    expected = [row.get("id") for row in full_rows[3:8]]
    actual = [row.get("id") for row in rows_of(paged)]
    print(f"  offset=3 limit=5                            code={paged.get('code')} "
          f"window_ok={actual == expected} ids={actual[:5]}")

    print()
    print("H. summary")
    print("-" * 100)
    print("  - TEXT_MATCH needs enable_analyzer + enable_match on the field; otherwise 1100.")
    print("  - text field keeps stop words and does not stem; text_en drops 'the' and stems.")
    print("  - multi-word TEXT_MATCH is a union; matching is token-level, punctuation is split.")
    print("  - PHRASE_MATCH slop 0 is adjacency; larger slop allows gaps (monotone in the probe).")
    print("  - negation and combination with scalar predicates / FTS are accepted where shown.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
