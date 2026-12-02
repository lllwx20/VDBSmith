# Qdrant P3：BM25 full-text search

日期：2026-11-28  
Qdrant：**1.20.2**

## 1. 实现

### 数据面

Qdrant 1.20 的 BM25 由 full-text payload index 提供：

```json
PUT /collections/{c}/index?wait=true
{
  "field_name": "title",
  "field_schema": {
    "type": "text",
    "scoring": true
  }
}
```

查询：

```json
POST /collections/{c}/points/query
{
  "query": {"text": "time travel"},
  "using": "title",
  "limit": 10,
  "with_payload": [...]
}
```

### Adapter

- `QDRANT_VOCABULARY.full_text_search` 声明 `source_is_field=True`；
- `QueryKind.FTS` 加入 Qdrant 支持族；
- `QdrantAdapter._fts_request`：
  - `query.text`
  - `using=text_field`
  - 可选 `filter` / `offset`
- BM25 加入 Qdrant similarity metrics，因此排序按 score 降序检查。

### CLI / State

Qdrant 的 text field 是 payload field 本身，没有 Milvus 的
`function_output` sparse field。`StateProfile` 新增：

```text
text_sources_are_fields
```

CLI 从 `FullTextSearchSpec.source_is_field` 推导：

```text
text_sources = {title: title}
```

不再触发“指向未声明 sparse field”的 state 校验错误。

### 能力边界

- `Qdrant` 没有 analyzer endpoint，因此 `text_profiles()` 仍为空；
- `supports_text_match=False`；
- FTS 不会生成 Milvus 的 TEXT_MATCH cross-endpoint companion；
- 当前 FTS oracle 只用响应 shape / ordering / 通用检查，不做 token-index exact containment。

## 2. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_fts
created=true
upserted=200
ready=true
```

### 100 条纯 FTS

```powershell
python -m vdbsmith --run-config run_config.qdrant_fts.json
```

```text
count=100
failed=0
kind_counts={fts:100}
oracle_checks=0
oracle_violations=0
violation_counts={}
response_checks=100
http_status={200:100}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-fts/20261128T083550Z-random/summary.json)

说明：

- 第一次运行时发现一个 **框架侧 similarity 配置遗漏**：`BM25` 不在
  `Qdrant.similarity_metrics` 中，导致 `check_ordering` 按 ascending 检查 BM25，误报 1 条
  ordering violation；
- 加入 `BM25` 后重跑 100 条为 0 failure / 0 violation。

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 888 tests in 16.0s
OK
```

新增测试：

- FTS vocabulary 声明；
- `query: {text: ...}` / `using` / filter / offset wire body；
- Qdrant text index `{"type":"text","scoring":true}`；
- BM25 排序方向。

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 4. 当前边界

- 没有 Qdrant analyzer/token profile，因此 exact containment 检查暂时沉默；
- 不支持 TEXT_MATCH/PHRASE_MATCH predicate；
- `text_fields` 目前只支持单个/多个 payload text field，不支持 function output；
- 还没有 multi-text-field 的 hybrid BM25 + dense 查询。

## 5. 后续

1. Qdrant JSON/array filter predicate；
2. nested filter 条件；
3. multi-text-field hybrid BM25 + dense；
4. 如果 Qdrant 暴露 tokenizer/analyzer，补 token profile；
5. 第三后端。
