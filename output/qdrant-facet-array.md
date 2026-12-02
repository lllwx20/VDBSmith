# Qdrant facet 专项：array / nullable

日期：2026-11-28  
Qdrant：**1.20.2**（实例已恢复）

## 1. 实现内容

### Profile

`ColumnProfile` 新增：

```text
nulls  # 显式 null / 缺值数量，不计入 counts
array  # counts 是数组元素 multiset，sum 可以大于非 null 行数
```

`summarize_columns(..., array_fields=...)`：

- 数组字段按元素计数；
- null 单独计数；
- 数组字段不计算 min/max；
- scalar 字段保持原行为。

### Qdrant data plane

- `QdrantSetupConfig` 允许 `array_fields`（仍拒绝 `json_fields` 查询谓词）；
- `QdrantDataPreparer.prepare()` 为 array field 创建 payload index：
  - `string` → `keyword`
  - `int` → `integer`
- `QdrantProfiler.columns()` 同时读取 scalar + array fields。

### Generator

facet 候选字段从 `scalar_fields` 扩展为 `scalar_fields + array_fields`：

- array facet 默认不带同字段 filter；
- 可带其他 scalar 字段 cross-filter；
- array field 不画 scalar equality filter。

### Oracle

`_complete_profile`：

- scalar：`sum(counts) + nulls == rows`
- array：只要求 `sampled == rows`
- facet 精确比较仍逐 value 对 `profile.counts`

`check_facet_total_count`：

- array 字段跳过（sum 可大于点数）；
- 有 null 的 scalar 字段跳过（facet 不返回 null bucket）。

## 2. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_array
created=true
upserted=120
```

### 100 条 facet

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.array.json --profile `
  --phase random --count 100 --seed 7 --facet-rate 1.0 --facet-filter-rate 0 `
  --hybrid-rate 0 --send --output-dir output/qdrant-facet-array 1> $null
```

```text
count=100
failed=0
http_status={200:100}
kind_counts={facet:100}
coverage_counts={facet:100, facet_exact:100}
response_checks=100
oracle_checks=13
oracle_violations=0
check_counts={facet_repeatability:13, response:13}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-facet-array/20261128T051831Z-random/summary.json)

### 实际字段覆盖

30 条 no-errors-only 检查：

```text
facets=30
key counts={category:9, note:7, nums:7, doc_id:4, tags:3}
```

确认 array、nullable scalar、普通 scalar 都被生成。

### Profile/facet 对齐

```text
count=120

note : sampled=120 nulls=60 array=False distinct=60 sum=60
tags : sampled=120 nulls=60 array=True  distinct=1  sum=60  (仅非 null 行有 "b")
nums : sampled=120 nulls=60 array=True  distinct=120 sum=120 (每行两个元素)

tags facet: hits=1  sum=60  [{"value":"b","count":60}]
nums facet: hits=120 sum=120 first values 1..5 each count 1
```

null 行不产生 facet bucket；array 的 count 是元素计数。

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

- array element multiset profile；
- array facet 精确 count；
- null scalar profile completeness；
- generator 生成 array facet 且不带同字段 filter；
- Qdrant array config / array payload index；
- Qdrant profiler 的 array/null 列。

## 4. 当前边界

- nested JSON / UUID facet key 尚未生成；
- 任意 filtered facet 的逐 bucket `points/count` companion 仍待做；
- 大数据/多 segment 的 `exact=false` / tie 顺序还没测。

## 5. 下一步

1. nested JSON / UUID facet key；
2. filtered facet 的逐 bucket count companion；
3. Qdrant FTS/BM25、JSON/array filter；
4. 第三后端验证。
