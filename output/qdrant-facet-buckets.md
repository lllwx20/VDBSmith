# Qdrant facet：filtered bucket 逐桶 points/count

日期：2026-11-28  
Qdrant：**1.20.2**

## 1. 实现

### Adapter

新增通用钩子：

```text
Adapter.facet_bucket_count_request(query, value) -> Request | None
```

Qdrant 实现：在原 filter 上追加

```json
{"key": "<facet-field>", "match": {"value": "<bucket>"}}
```

然后用 `POST /collections/{c}/points/count` 返回该 bucket 的独立 count。

### Engine

`_check_facet` 在 filtered + `exact=true` 时：

1. 先查 filtered population total（原有 `facet_total_count`）；
2. 对返回的每个 facet bucket：
   - 构造并执行 per-bucket `points/count`；
   - 收集 `value -> count`；
3. 调用 `check_facet_bucket_counts` 比较 bucket count。

array field 跳过 bucket count：Qdrant facet 按元素计数，而 `points/count` 按 point 计数，数组重复元素
时两者没有一一对应关系。

### Oracle

新增：

```text
CHECK_FACET_BUCKET = "facet_bucket_count"
```

比较每个返回 bucket 的 `count` 与独立 count；bucket 请求失败或缺失时保持沉默，不误报。

## 2. Live 验证

使用 [qdrant_config.nested.json](qdrant_config.nested.json)：

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.nested.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.nested.json --profile `
  --phase random --count 60 --seed 7 --facet-rate 1.0 --facet-filter-rate 1.0 `
  --facet-exact-rate 1.0 --hybrid-rate 0 --send `
  --output-dir output/qdrant-facet-buckets-filtered 1> $null
```

结果：

```text
count=60
failed=0
oracle_violations=0
violation_counts={}
check_counts={
  facet_bucket_count: 5,
  facet_repeatability: 7,
  facet_total_count: 5,
  response: 7
}
http_status={200:60}
serialization_errors=0
transport_errors=0
```

说明 filtered facet 的逐 bucket `points/count` 已经实际执行，且没有 mismatch。

[summary](output/qdrant-facet-buckets-filtered/20261128T074953Z-random/summary.json)

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 870 tests in 15.4s
OK
```

新增测试：

- bucket count 请求保留原 filter 并追加 `match`；
- 每个 bucket 的 count 与独立 count 一致时通过；
- mismatch 时产生 `facet_bucket_count` violation。

## 4. 当前边界

- array bucket 跳过（element multiplicity ≠ point count）；
- `exact=false` 不跑 bucket count；
- 逐 bucket 请求会增加 filtered facet 的请求量，当前只在 oracle 抽样路径执行；
- nested object array / `nested` payload type 还未覆盖。

## 5. 下一步

1. 大数据/多 segment 的 `exact=false` 与 tie；
2. Qdrant FTS/BM25；
3. JSON/array 查询谓词；
4. 第三后端。
