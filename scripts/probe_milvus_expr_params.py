"""Measure the ``exprParams`` filter-template surface (Milvus v3.0.3).

Read-only. The template feature is one body field plus one expression convention: the filter
contains ``{name}`` placeholders and ``exprParams`` supplies one typed value per name. Everything
the implementation and its equivalence oracle assert has to come from here:

* which placeholder spellings lex,
* which JSON value types are accepted (and which are refused, with what code),
* whether the value is parsed as expression text or bound as a typed value (escaping, int64),
* where a placeholder may appear (comparison, ``in`` list, ``like`` pattern),
* what a missing, null, object, nested or empty-array value does,
* and whether a template request returns exactly the literal request's rows.

Run against the M1 collection (``vdbfuzz_m1_full``)::

    python scripts/probe_milvus_expr_params.py > output/m2_expr_params_probe.txt 2>&1

Only ``POST /v2/vectordb/entities/{query,search}`` reads are issued.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_COLLECTION", "vdbfuzz_m1_full")
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
QUERY = f"{BASE}/v2/vectordb/entities/query"
SEARCH = f"{BASE}/v2/vectordb/entities/search"
VECTOR = [0.01] * 128


def post(label: str, url: str, **body) -> dict:
    payload = {"collectionName": COLL, **body}
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=HEADERS, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            reply = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        reply = json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"  {label:58s} TRANSPORT {error}")
        return {}
    rows = reply.get("data") if isinstance(reply.get("data"), list) else []
    print(f"  {label:58s} code={reply.get('code')!s:5s} rows={len(rows):4d} {str(reply.get('message') or '')[:100]}")
    return reply


def query(label: str, limit: int = 3, **body) -> dict:
    return post(label, QUERY, limit=limit, outputFields=["id", "price", "category"], **body)


def search(label: str, limit: int = 3, **body) -> dict:
    return post(
        label,
        SEARCH,
        data=[VECTOR],
        annsField="embedding",
        limit=limit,
        outputFields=["id"],
        searchParams={"metric_type": "COSINE"},
        **body,
    )


def ids(reply: dict) -> list:
    return [row.get("id") for row in (reply.get("data") or []) if isinstance(row, dict)]


print(f"target={BASE} collection={COLL}")

print("\n== placeholder spelling (query endpoint)")
query("baseline literal price > 100", filter="price > 100")
query("template {p0}", filter="price > {p0}", exprParams={"p0": 100})
query("template with spaces { p0 }", filter="price > { p0 }", exprParams={"p0": 100})
query("empty braces {}", filter="price > {}", exprParams={"": 100})
query("dashed name {p-0}", filter="price > {p-0}", exprParams={"p-0": 100})
query("dotted name {p.0}", filter="price > {p.0}", exprParams={"p.0": 100})
query("numeric start {0p}", filter="price > {0p}", exprParams={"0p": 100})
query("double braces {{p0}}", filter="price > {{p0}}", exprParams={"p0": 100})
query("placeholder inside quotes \"{p0}\"", filter='price > "{p0}"', exprParams={"p0": 100})

print("\n== value types")
query("int", filter="price > {p}", exprParams={"p": 100})
query("float", filter="price > {p}", exprParams={"p": 100.5})
query("bool vs int field", filter="price > {p}", exprParams={"p": True})
query("string vs int field", filter="price > {p}", exprParams={"p": "100"})
query("string equality", filter="category == {c}", exprParams={"c": "alpha"})
query("array in", filter="id in {xs}", exprParams={"xs": [0, 1, 2]})
query("array in, strings", filter="category in {cs}", exprParams={"cs": ["alpha", "beta"]})
query("empty array in", filter="id in {xs}", exprParams={"xs": []})
query("nested array", filter="id in {xs}", exprParams={"xs": [[1, 2]]})
query("array of mixed types", filter="id in {xs}", exprParams={"xs": [1, "a"]})

print("\n== malformed values")
query("null value", filter="price > {p}", exprParams={"p": None})
query("object value", filter="price > {p}", exprParams={"p": {"a": 1}})
query("missing parameter", filter="price > {absent}", exprParams={})
query("no exprParams at all", filter="price > {absent}")
query("extra unreferenced parameter", filter="price > 100", exprParams={"unused": 1})
query("duplicate placeholder twice", filter="price > {p} && price < {p}", exprParams={"p": 100})
query("reserved __pk_ids", filter="id in {__pk_ids}", exprParams={"__pk_ids": [1, 2]})

print("\n== placeholder positions")
query("in list with array", filter="id in {xs}", exprParams={"xs": [3, 4]}, limit=5)
query("like pattern", filter="category like {pat}", exprParams={"pat": "%alpha%"}, limit=5)
query("not in array", filter="id not in {xs}", exprParams={"xs": [3, 4]}, limit=5)
query("is null position", filter="category is {p}", exprParams={"p": "null"})
query("field position", filter="{f} == 1", exprParams={"f": "id"})
query("template inside and", filter="price > {lo} && price < {hi}", exprParams={"lo": 10, "hi": 20})

print("\n== value binding: escaping and fidelity")
query("string with a quote", filter="category == {c}", exprParams={"c": 'quote"inside'})
query("string with a backslash", filter="category == {c}", exprParams={"c": "back\\slash"})
query("string with a newline", filter="category == {c}", exprParams={"c": "new\nline"})
query("int64 above 2^53", filter="id == {p}", exprParams={"p": 9007199254740993})
query("literal int64 above 2^53", filter="id == 9007199254740993")
query("int64 max", filter="id == {p}", exprParams={"p": 9223372036854775807})
query("int64 min", filter="id == {p}", exprParams={"p": -9223372036854775808})
query("2^64 out of range", filter="id == {p}", exprParams={"p": 18446744073709551616})

print("\n== equivalence: template response == literal response")
literal = query("literal price > 100 && price < 200", filter="price > 100 && price < 200", limit=20)
template = query(
    "template price > {lo} && price < {hi}",
    filter="price > {lo} && price < {hi}",
    exprParams={"lo": 100, "hi": 200},
    limit=20,
)
print(f"      literal ids={ids(literal)[:8]}")
print(f"      templated ids={ids(template)[:8]}")
print(f"      identical={ids(literal) == ids(template)}")

literal_in = query("literal id in [0,1,2]", filter="id in [0, 1, 2]", limit=20)
template_in = query("template id in {xs}", filter="id in {xs}", exprParams={"xs": [0, 1, 2]}, limit=20)
print(f"      identical in-list={ids(literal_in) == ids(template_in)}")

literal_like = query("literal like", filter='category like "%alpha%"', limit=20)
template_like = query("template like", filter="category like {pat}", exprParams={"pat": "%alpha%"}, limit=20)
print(f"      identical like={ids(literal_like) == ids(template_like)}")

print("\n== search endpoint accepts exprParams too")
search("search template filter", filter="price > {p}", exprParams={"p": 100})
search("search literal filter", filter="price > 100")

sys.exit(0)
