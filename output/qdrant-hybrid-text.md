# Qdrant hybrid：BM25 text prefetch + dense

日期：2026-11-30  
Qdrant：**1.20.2**

## 1. 实现

### Generator

Qdrant 的 `full_text_search.source_is_field=True`。hybrid 来源现在是：

```text
dense vector_fields + text_sources（Qdrant payload text fields）
```

Milvus 仍使用：

```text
dense vector_fields + text_vector_fields（function_output sparse fields）
```

`sub_request` 对 Qdrant text field 生成原始文本，对 dense field 生成向量。

### Adapter

Qdrant hybrid prefetch 支持两种 query：

```json
{"query": [0.1, 0.2], "using": "embedding", "limit": 10}
{"query": {"text": "wireless"}, "using": "title", "limit": 10}
```

顶层融合仍是：

```json
{"query": {"rrf": {"k": 60}}, "prefetch": [...]}
```

text prefetch 也支持 filter。

### Oracle 边界

`hybrid_companions_for` 遇到 text sub 时返回空，因此：

- 不做 hybrid 子请求的 dense replay；
- 不做 BM25 + dense 的逐子集精确比较；
- 仍做响应 shape / prefix / 通用 filtered search 检查。

## 2. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_fts
created=true
upserted=200
ready=true
```

### 100 条 hybrid

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.fts.json --profile `
  --phase random --count 100 --seed 7 `
  --hybrid-rate 1.0 --fts-rate 0 --facet-rate 0 --scalar-query-rate 0 `
  --negative-rate 0 --send --output-dir output/qdrant-hybrid-text 1> $null
```

```text
count=100
failed=0
kind_counts={filtered_vector:31, hybrid:56, vector:13}
oracle_checks=4
oracle_violations=0
violation_counts={}
check_counts={prefix:1, response:4, search_query_subset:3}
http_status={200:100}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-hybrid-text/20261130T020951Z-random/summary.json)

### 实际 prefetch 形状

30 条 no-errors-only 中 28 条 hybrid，示例：

```json
{
  "query": {"rrf": {"k": 60}},
  "prefetch": [
    {"query": [0.92, 0.69, ...], "using": "embedding", "limit": 33},
    {"query": {"text": "vector"}, "using": "title", "limit": 13}
  ]
}
```

也观察到 text prefetch 带 filter：

```json
{"query": {"text": "search"}, "using": "title", "limit": 50,
 "filter": {"must": [{"key": "category", "match": {"value": "..."}}]}}
```

Qdrant 全部接受，0 failure。

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 888 tests in 16.9s
OK
```

测试更新：

- Qdrant hybrid 接受 text prefetch；
- prefetch body 是 `{"query":{"text":...},"using":field}`；
- dense prefetch 保持原样；
- 非 RRF 融合仍被拒绝。

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 4. 当前边界

- hybrid text 子请求没有独立 oracle replay；
- BM25 分数与 RRF 分数的精确重算未开启；
- text prefetch 的 filter 仍是 scalar filter，不含 JSON/array/nested；
- Qdrant 仍无 analyzer/token profile。

## 5. 下一步

1. third backend（Weaviate/pgvector）；
2. Qdrant token profile / BM25 exact scoring；
3. hybrid text sub 的 FTS replay companion；
4. 更复杂的 nested / JSON hybrid filters。
