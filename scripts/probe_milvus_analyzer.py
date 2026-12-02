"""Measure the REST ``run_analyzer`` endpoint (Milvus v3.0.3).

Read-only. Everything the TEXT_MATCH / FTS / text-profile work needs to know about the analyzer
comes from here rather than from the source: the request shape, which analyzer a field actually
uses, what ``withDetail``/``withHash`` add, how offsets are counted, and which malformed forms are
refused.

Run against the FTS collection (``vdbfuzz_p2_fts``: ``text`` standard analyzer, ``text_en`` english
analyzer, both with ``enable_match``) so the field-vs-params comparison covers both analyzers::

    python scripts/probe_milvus_analyzer.py > output/m2_analyzer_probe.txt 2>&1

Only ``POST /v2/vectordb/common/run_analyzer`` is issued.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("MILVUS_URI", "http://172.29.7.236:19530").rstrip("/")
TOKEN = os.environ.get("MILVUS_TOKEN", "root:Milvus")
COLL = os.environ.get("MILVUS_FTS_COLLECTION", "vdbfuzz_p2_fts")
URL = f"{BASE}/v2/vectordb/common/run_analyzer"
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}


def post(payload: dict) -> dict:
    request = urllib.request.Request(
        URL, data=json.dumps(payload).encode(), headers=HEADERS, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        return json.loads(error.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"code": -1, "message": f"TRANSPORT {error}"}


def results_of(reply: dict) -> list[dict]:
    data = reply.get("data")
    if not isinstance(data, dict):
        return []
    results = data.get("results")
    return [item for item in results if isinstance(item, dict)] if isinstance(results, list) else []


def token_names(reply: dict, index: int = 0) -> list[str]:
    results = results_of(reply)
    if index >= len(results):
        return []
    tokens = results[index].get("tokens")
    if not isinstance(tokens, list):
        return []
    return [str(token.get("token")) for token in tokens if isinstance(token, dict)]


def preview(tokens: list[str], limit: int = 8) -> str:
    shown = tokens[:limit]
    suffix = " ..." if len(tokens) > limit else ""
    return f"{shown}{suffix}"


def case(label: str, payload: dict, *, show_tokens: bool = True) -> dict:
    reply = post(payload)
    results = results_of(reply)
    names = token_names(reply)
    print(
        f"  {label:52s} code={reply.get('code')!s:5s} results={len(results)} "
        f"tokens={preview(names) if show_tokens else '-'} "
        f"{str(reply.get('message') or '')[:70]}"
    )
    return reply


def detail_case(label: str, payload: dict) -> dict:
    reply = post(payload)
    results = results_of(reply)
    print(f"  {label:52s} code={reply.get('code')!s:5s} results={len(results)}")
    if results:
        for index, token in enumerate(results[0].get("tokens") or []):
            if index >= 6:
                print("      ...")
                break
            print(f"      token[{index}] = {json.dumps(token, ensure_ascii=False)}")
    if reply.get("message"):
        print(f"      message = {reply.get('message')}")
    return reply


def same_tokens(left: dict, right: dict) -> bool:
    return token_names(left) == token_names(right)


def main() -> int:
    base = {"collectionName": COLL}
    print(f"target {BASE} collection={COLL}")
    print("=" * 100)
    print("A. request shape / response shape")
    print("-" * 100)
    field = {**base, "fieldName": "text", "text": ["wireless headphones"]}
    detail_case("fieldName + text, no detail", field)
    detail_case("fieldName + text, withDetail", {**field, "withDetail": True})
    detail_case("fieldName + text, withDetail + withHash",
                {**field, "withDetail": True, "withHash": True})
    detail_case("fieldName + text, withHash only", {**field, "withHash": True})

    print()
    print("B. multiple texts / alignment / repetition")
    print("-" * 100)
    multi = {**base, "fieldName": "text",
             "text": ["wireless headphones", "red shoes", "wireless headphones"]}
    reply = case("three texts (one repeated)", multi)
    results = results_of(reply)
    if len(results) == 3:
        first = [str(t.get("token")) for t in results[0].get("tokens") or []]
        second = [str(t.get("token")) for t in results[1].get("tokens") or []]
        third = [str(t.get("token")) for t in results[2].get("tokens") or []]
        print(f"  results[0] == results[2] (repeated text) : {first == third}")
        print(f"  results[0] != results[1] (different text): {first != second}")
    repeat = post(field)
    print(f"  repeatability (same request twice)        : {same_tokens(reply, repeat)}")

    print()
    print("C. empty / missing / oversized inputs")
    print("-" * 100)
    case("empty string text", {**base, "fieldName": "text", "text": [""]})
    case("empty text list", {**base, "fieldName": "text", "text": []})
    case("text missing entirely", {**base, "fieldName": "text"})
    case("text not a list", {**base, "fieldName": "text", "text": "wireless"})
    case("text list with a non-string", {**base, "fieldName": "text", "text": [1]})
    case("1000-char text on a 512-char field",
         {**base, "fieldName": "text", "text": ["word " * 200]})

    print()
    print("D. analyzerParams (JSON inside a string) vs fieldName")
    print("-" * 100)
    probe_text = ["Foxes running quickly to the shop"]
    by_field = post({**base, "fieldName": "text", "text": probe_text})
    print(f"  fieldName=text        -> code={by_field.get('code')} {token_names(by_field)}")
    by_field_en = post({**base, "fieldName": "text_en", "text": probe_text})
    print(f"  fieldName=text_en     -> code={by_field_en.get('code')} "
          f"{token_names(by_field_en)} {str(by_field_en.get('message') or '')[:40]}")
    for label, params in [
        ("standard", '{"type":"standard"}'),
        ("english", '{"type":"english"}'),
        ("chinese", '{"type":"chinese"}'),
        ("jieba tokenizer", '{"tokenizer":"jieba"}'),
        ("invalid type", '{"type":"nope"}'),
        ("invalid JSON", '{"type":'),
        ("object instead of string", {"type": "english"}),
        ("empty string", ""),
    ]:
        payload = {"text": probe_text, "analyzerParams": params}
        if label == "object instead of string":
            reply = post(payload)
            print(f"  analyzerParams={label:24s} -> code={reply.get('code')} "
                  f"tokens={token_names(reply)} msg={str(reply.get('message') or '')[:70]}")
        else:
            reply = case(f"analyzerParams={label}", payload)
            if label in {"standard", "english"}:
                print(f"      tokens = {token_names(reply)}")
    standard = post({"text": probe_text, "analyzerParams": '{"type":"standard"}'})
    print(f"  fieldName == standard params              : {same_tokens(by_field, standard)}")
    english = post({"text": probe_text, "analyzerParams": '{"type":"english"}'})
    print(f"  fieldName == english params               : {same_tokens(by_field, english)}")
    print(f"  fieldName=text_en == english params       : {same_tokens(by_field_en, english)}")
    print(f"  fieldName=text_en != fieldName=text       : {not same_tokens(by_field_en, by_field)}")

    both = post({**base, "fieldName": "text", "analyzerParams": '{"type":"english"}',
                 "text": probe_text})
    print(f"  both fieldName and analyzerParams          -> code={both.get('code')} "
          f"tokens={token_names(both)}")
    print(f"      same as fieldName                     : {same_tokens(by_field, both)}")
    print(f"      same as english                       : {same_tokens(english, both)}")

    print()
    print("E. analyzerNames")
    print("-" * 100)
    for names in (["english"], ["standard"], ["nope"]):
        reply = post({"text": probe_text, "analyzerNames": names})
        print(f"  analyzerNames={names!s:18s} -> code={reply.get('code')} "
              f"tokens={token_names(reply)} msg={str(reply.get('message') or '')[:60]}")
    reply = post({**base, "fieldName": "text", "analyzerNames": ["english"], "text": probe_text})
    print(f"  fieldName + analyzerNames=[english]        -> code={reply.get('code')} "
          f"tokens={token_names(reply)}")

    print()
    print("F. unknown field / collection")
    print("-" * 100)
    case("unknown fieldName", {**base, "fieldName": "no_such_field", "text": probe_text})
    case("unknown collection", {"collectionName": "no_such_collection",
                                "fieldName": "text", "text": probe_text})
    case("no collection, no field, params only",
         {"analyzerParams": '{"type":"english"}', "text": probe_text})
    case("no collection, no field, no params", {"text": probe_text})

    print()
    print("G. offsets: ASCII vs Chinese")
    print("-" * 100)
    detail_case("english detail on ASCII",
                {"text": ["Foxes running quickly"], "analyzerParams": '{"type":"english"}',
                 "withDetail": True})
    chinese_detail = post({"text": ["无线耳机很好用"], "analyzerParams": '{"type":"chinese"}',
                           "withDetail": True})
    print(f"  type=chinese detail                      code={chinese_detail.get('code')}")
    chinese_results = results_of(chinese_detail)
    if chinese_results:
        for index, token in enumerate(chinese_results[0].get("tokens") or []):
            if index >= 6:
                break
            value = str(token.get("token"))
            start = token.get("startOffset")
            end = token.get("endOffset")
            span = None if not isinstance(start, int) or not isinstance(end, int) else end - start
            print(f"      token[{index}] = {json.dumps(token, ensure_ascii=False)} "
                  f"span={span} chars={len(value)} bytes={len(value.encode('utf-8'))}")
    jieba = post({"text": ["无线耳机很好用"], "analyzerParams": '{"tokenizer":"jieba"}',
                  "withDetail": True})
    print(f"  tokenizer=jieba                          code={jieba.get('code')} "
          f"tokens={token_names(jieba)} msg={str(jieba.get('message') or '')[:70]}")
    no_hints = post({"text": ["Foxes running quickly to the shop"]})
    print(f"  no collection/field/params (default)     -> {token_names(no_hints)}")

    print()
    print("H. hash stability and width")
    print("-" * 100)
    hashed = post({"text": ["Foxes running quickly"], "analyzerParams": '{"type":"english"}',
                   "withHash": True})
    hashed_again = post({"text": ["Foxes running quickly"], "analyzerParams": '{"type":"english"}',
                         "withHash": True})
    tokens = results_of(hashed)
    if tokens:
        values = [token.get("hash") for token in tokens[0].get("tokens") or []]
        print(f"  hashes = {values}  widths = {[len(str(v)) for v in values]}")
    print(f"  same hashes on repeat                    : {same_tokens(hashed, hashed_again)}")
    detail = post({"text": ["Foxes running quickly"], "analyzerParams": '{"type":"english"}',
                   "withDetail": True})
    print(f"  withHash does not change tokens          : {same_tokens(hashed, detail)}")

    print()
    print("I. summary")
    print("-" * 100)
    print("  - fieldName uses the collection field's analyzer; analyzerParams overrides it.")
    print("  - withDetail adds startOffset/endOffset/position/positionLength; withHash adds hash.")
    print("  - token sequence must be identical when withDetail/withHash are toggled.")
    print("  - offsets are reported exactly as the server returns them; the TEXT_MATCH probe")
    print("    decides whether they are bytes or characters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
