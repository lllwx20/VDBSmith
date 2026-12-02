"""Discover the escape sequences Milvus accepts in a string literal, and what the data holds.

Read-only (search only). Feeds the escaping rules in :func:`vdbsmith.adapters.milvus.milvus_literal`.
"""
from __future__ import annotations

import collections
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

SEARCH = "http://127.0.0.1:19530/v2/vectordb/entities/search"
H = {"Content-Type": "application/json", "Authorization": "Bearer root:Milvus"}
COLL = "vdbfuzz_demo"
VEC = [((i * 37) % 100) / 100.0 - 0.5 for i in range(128)]


def search(expr: str | None, limit: int = 10, output: list[str] | None = None) -> dict:
    body = {
        "collectionName": COLL,
        "data": [VEC],
        "annsField": "embedding",
        "limit": limit,
        "filter": expr,
        "outputFields": output or [],
        "searchParams": {"metric_type": "COSINE", "params": {}},
    }
    req = urllib.request.Request(SEARCH, data=json.dumps(body).encode(), headers=H, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        payload = json.loads(error.read().decode("utf-8", "replace"))
    return payload


def show(label: str, expr: str) -> None:
    payload = search(expr)
    code = payload.get("code")
    message = (payload.get("message") or "")[:110].replace("\n", " ")
    mark = "ACCEPT" if code == 0 else "REJECT"
    print(f"  {mark:6s} {label:34s} code={code:<5} {message}")


print("=== A. what the data actually contains (categories) ===")
payload = search(None, limit=16384, output=["category"])
rows = payload.get("data") or []
categories = collections.Counter()
for row in rows:
    value = row.get("category")
    if isinstance(value, str):
        categories[value] += 1
interesting = {v: n for v, n in categories.items() if any(ch in v for ch in '\\"\n\t\r%_\'*') or len(v) > 40}
print(f"  rows={len(rows)} distinct categories={len(categories)}")
print(f"  categories with special characters: {interesting if interesting else 'none'}")
print(f"  sample values: {list(categories)[:6]}")

print("\n=== B. escape sequences (hand-written expressions; body JSON-encoded) ===")
cases = [
    ("plain ascii", 'category == "book"'),
    ("empty", 'category == ""'),
    ("escaped double quote", 'category == "a\\"b"'),
    ("escaped backslash", 'category == "a\\\\b"'),
    ("escaped newline \\n", 'category == "a\\nb"'),
    ("escaped carriage return \\r", 'category == "a\\rb"'),
    ("escaped tab \\t", 'category == "a\\tb"'),
    ("escaped backspace \\b", 'category == "a\\bb"'),
    ("escaped formfeed \\f", 'category == "a\\fb"'),
    ("escaped slash \\/", 'category == "a\\/b"'),
    ("escaped single quote \\'", 'category == "a\\\'b"'),
    ("unicode escape \\u0041", 'category == "\\u0041"'),
    ("unicode escape CJK \\u4e2d", 'category == "\\u4e2d"'),
    ("unknown escape \\a", 'category == "a\\ab"'),
    ("unknown escape \\v", 'category == "a\\vb"'),
    ("unknown escape \\0", 'category == "a\\0b"'),
    ("unknown escape \\x41", 'category == "a\\x41b"'),
    ("unknown escape \\z", 'category == "a\\zb"'),
    ("raw tab inside literal", 'category == "a\tb"'),
    ("raw carriage return inside", 'category == "a\rb"'),
    ("raw vertical tab inside", 'category == "a\x0bb"'),
    ("raw formfeed inside", 'category == "a\x0cb"'),
    ("raw DEL inside", 'category == "a\x7fb"'),
    ("nul escape \\u0000", 'category == "a\\u0000b"'),
    ("trailing lone backslash", 'category == "a\\"'),
    ("quote then backslash", 'category == "\\""'),
    ("backslash then quote", 'category == "\\\\"'),
    ("percent", 'category == "%"'),
    ("underscore", 'category == "_"'),
    ("star", 'category == "*"'),
    ("single quote", 'category == "\'"'),
]
for label, expr in cases:
    show(label, expr)

print("\n=== C. what an accepted escape means (match counts against real values) ===")
# The categories are plain words, so an escape that denotes the plain letter must match the
# same rows as the unescaped spelling. That distinguishes "means the character" from
# "accepted but means something else".
semantics = [
    ('baseline "beta"', 'category == "beta"'),
    ('"bet\\u0061" (= beta)', 'category == "bet\\u0061"'),
    ('"bet\\x61" (= beta)', 'category == "bet\\x61"'),
    ('"bet\\a" (letter a or BEL?)', 'category == "bet\\a"'),
    ('baseline "alpha"', 'category == "alpha"'),
    ('"alph\\a" (letter a or BEL?)', 'category == "alph\\a"'),
    ('"alph\\u0061" (= alpha)', 'category == "alph\\u0061"'),
    ('"\\u0062eta" (= beta)', 'category == "\\u0062eta"'),
    ('"beta\\u0000" (nul appended)', 'category == "beta\\u0000"'),
]
for label, expr in semantics:
    payload = search(expr, limit=16384)
    rows = payload.get("data") or []
    print(f"  matches={len(rows):5d} code={payload.get('code')}  {label}")

print("\n=== D. values rendered through the adapter (must all be accepted) ===")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vdbsmith.adapters.milvus import milvus_filter  # noqa: E402
from vdbsmith.models import Filter  # noqa: E402
from vdbsmith.randomgen import STRING_VALUES  # noqa: E402

values = list(STRING_VALUES) + [
    "\\",
    '"',
    '\\"',
    "\\\\",
    "trailing\\",
    "a\\/b",
    "a\\0b",
    "a\\zb",
    "".join(chr(code) for code in range(0x20)),
    "del\x7f",
    "nul\x00byte",
    "mixed \\\" \n\t\r end",
    "100% match_like*",
    "x" * 300,
    "zh-中文",
]
failures = []
for value in values:
    expr = milvus_filter(Filter("category", "==", value))
    payload = search(expr, limit=10)
    code = payload.get("code")
    status = "ACCEPT" if code == 0 else "REJECT"
    if code != 0:
        failures.append((value, expr, payload.get("message")))
    print(f"  {status:6s} {expr[:78]!r}")

print(f"\n  {len(values) - len(failures)}/{len(values)} accepted")
for value, expr, message in failures:
    print(f"  FAILED for {value!r}: {expr}\n    {message}")
sys.exit(1 if failures else 0)
