# Qdrant nested object-array filter

日期：2026-11-29  
Qdrant：**1.20.2**

## 1. 关键语义

Object-array 上：

```text
items[].kind == "a"
```

作为**普通 key** 可以过滤，但两个条件：

```text
items[].kind == "a" && items[].n >= 0
```

若直接放在同一个 `must` 里，会分别匹配不同 element，语义是错的。Qdrant 要求：

```json
{
  "nested": {
    "key": "items",
    "filter": {
      "must": [
        {"key": "kind", "match": {"value": "a"}},
        {"key": "n", "range": {"gte": 0}}
      ]
    }
  }
}
```

注意 nested 内部 key 是相对路径 `kind` / `n`，不是 `items[].kind`。

## 2. 实现

### Generator

`json_array_filter` 现在会在 `state.object_array_paths` 上生成：

```text
items[].kind == "a"
items[].n >= 0
items[].kind == "a" && items[].n >= 0
```

同一 root 的两个属性有约 50% 概率一起出现，用来覆盖 same-element AND。

### Adapter

`_raw_qdrant_filter` 把 object-array 条件按 root 分组：

```text
items[].kind ... + items[].n ...  ->  nested(key=items, filter.must=[kind, n])
```

每个属性条件使用相对 key；`!=` 放在 nested 的 `must_not`。

### Oracle 边界

RawFilter 仍没有客户端行级求值；验证依赖：

- Qdrant 200；
- filtered search ↔ scalar query companion 的 id subset；
- 自然覆盖 same-element nested filter 形状。

## 3. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_objarray
created=true
upserted=120
ready=true
```

### 100 条 object-array filter

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.object_array.json --profile `
  --phase random --count 100 --seed 11 `
  --json-array-rate 1.0 `
  --hybrid-rate 0 --facet-rate 0 --scalar-query-rate 0 --negative-rate 0 `
  --send --output-dir output/qdrant-object-array-filters 1> $null
```

```text
count=100
failed=0
kind_counts={filtered_vector:100}
coverage_counts={filtered:100, json_array_filter:100, nq_gt1:15, offset:23}
oracle_violations=0
violation_counts={}
check_counts={response:13, search_query_subset:13}
http_status={200:100}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-object-array-filters/20261129T020248Z-random/summary.json)

### 双属性 nested 覆盖

30 条 no-errors-only：

```text
raw filters: 30
two-condition filters: 16
```

示例：

```text
items[].kind == "a" && items[].n >= 0
```

渲染：

```json
{
  "must": [
    {
      "nested": {
        "key": "items",
        "filter": {
          "must": [
            {"key": "kind", "match": {"value": "a"}},
            {"key": "n", "range": {"gte": 0}}
          ]
        }
      }
    }
  ]
}
```

## 4. 测试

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

- `items[].kind` / `items[].n` 分组为 `nested(key=items)`；
- nested 内部使用相对 key；
- 同 root 两个属性的 `must` 合并。

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 5. 当前边界

- 只覆盖 generator 的单层 object-array 谓词；
- 不支持 nested 内的 OR / 复杂树；
- 没有客户端 nested 语义求值；
- object array 的 facet 和 filter 目前是同一 shape，但 filter 不会选用 array length/位置表达式。

## 6. 下一步

1. Qdrant multi-text-field BM25 + dense hybrid；
2. 更复杂的 nested 条件树；
3. 第三后端（Weaviate/pgvector）。
