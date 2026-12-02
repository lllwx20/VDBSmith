# Qdrant JSON/array filter predicate

日期：2026-11-29  
Qdrant：**1.20.2**

## 1. 实现

### RawFilter 翻译

Generator 的 JSON/array 谓词仍是 backend-neutral 的表达式字符串，例如：

```text
meta["color"] == "red"
meta is not null
array_contains(tags, "a")
array_length(tags) >= 1
tags[0] == "a"
```

Qdrant adapter 新增 `_raw_qdrant_filter`，把它翻译为 Qdrant Filter：

| generator expression | Qdrant condition |
| --- | --- |
| `meta["color"] == "red"` | `{"key":"meta.color","match":{"value":"red"}}` |
| `meta["n"] >= 0` | `{"key":"meta.n","range":{"gte":0}}` |
| `meta is null` | `{"is_null":{"key":"meta"}}` |
| `meta is not null` | `must_not: is_null(meta)` |
| `array_contains(tags,"a")` | `{"key":"tags","match":{"value":"a"}}` |
| `array_length(tags) >= 1` | `{"key":"tags","values_count":{"gte":1}}` |
| `array_length(tags) == 2` | `values_count: {gte:2,lte:2}` |
| `tags[0] == "a"` | `{"key":"tags[0]","match":{"value":"a"}}` |
| `pred1 && pred2` | `must` / `must_not` 列表 |

### Capability

`supports_json_array_filter=True`，因此 generator 的 `--json-array-rate` 现在会在 Qdrant 上生成
这些谓词。

### Oracle 边界

`RawFilter` 的客户端求值仍不参与 `check_filter`；当前验证依赖：

- 服务端 200 / 无 transport error；
- filtered search ↔ scalar query companion 的 id subset；
- prefix / offset window 等通用响应关系。

## 2. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_filters
created=true
upserted=160
ready=true
```

### 200 条 JSON/array filter workload

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.filters.json --profile `
  --phase random --count 200 --seed 7 `
  --json-array-rate 0.5 `
  --hybrid-rate 0 --facet-rate 0 --scalar-query-rate 0 --negative-rate 0 `
  --send --output-dir output/qdrant-json-filters 1> $null
```

结果：

```text
count=200
failed=0
kind_counts={filtered_vector:173, vector:27}
coverage_counts={
  filtered:173,
  json_array_filter:109,
  nq_gt1:35,
  offset:38
}
oracle_violations=0
violation_counts={}
check_counts={
  offset_window:2,
  prefix:3,
  response:17,
  search_query_subset:12
}
http_status={200:200}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-json-filters/20261129T014039Z-random/summary.json)

### 实际谓词覆盖

50 条 no-errors-only：

```text
raw filters: 50
first-token coverage:
  meta is ...
  meta["color"] ...
  meta["n"] ...
  array_length(tags) ...
  array_length(nums) ...
  array_contains(tags, ...)
  array_contains(nums, ...)
  tags[0] ...
  nums[0] ...
```

Qdrant 全部接受，0 failure。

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

- JSON nested compare / range；
- null / not null；
- array contains / length / index；
- `&&` 的 must/must_not 组合；
- capability 声明。

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 4. 当前边界

- 只覆盖 generator 当前会生成的表达式子集；
- object-array 的 filter 条件还未生成（目前只用于 facet）；
- RawFilter 仍没有客户端行级求值；
- 多条件跨数组元素的 AND 语义还没有专门 oracle；
- nested object array / nested filter 的完整条件待后续。

## 5. 下一步

1. nested filter 条件（`items[].kind` 的查询谓词）；
2. Qdrant multi-text-field BM25 + dense hybrid；
3. 第三后端；
4. 更完整的 RawFilter 行级 oracle。
