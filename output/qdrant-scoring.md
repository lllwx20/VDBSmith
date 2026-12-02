# Qdrant scoring / search-parameter boundaries

日期：2026-12-01

## 1. 覆盖

固定 4-D 几何：

```text
1: [1,0,0,0]      2: [.8,.6,0,0]    3: [.6,.8,0,0]
4: [0,1,0,0]      5: [-1,0,0,0]     6: [0,0,1,0]
7: [0,0,0,1]      8: [.5,.5,.5,.5]
```

查询向量 `[1,0,0,0]`，COSINE。

覆盖：

```text
score_threshold = 0.6 精确边界
score_threshold 略高/略低
exact=true
exact=false + hnsw_ef=1
hnsw_ef=0
hnsw_ef=-1
acorn 正常 struct
acorn 错误 bool
filtered exact
```

## 2. 结果

```text
OK   threshold equal 0.6          expected_ids=[1,2] actual=[1,2]
OK   threshold above 0.6          expected_ids=[1,2] actual=[1,2]
OK   threshold below 0.6          expected_ids=[1,2,3] actual=[1,2,3]
OK   exact true                   count=8 top=1
OK   exact false hnsw_ef=1        count=8 top=1
OK   hnsw_ef=0                    expected_status=422 actual=422
OK   hnsw_ef=-1                   expected_status=400 actual=400
OK   acorn filtered               expected_ids=[1,2] actual=[1,2]
OK   acorn bool is invalid        expected_status=400 actual=400
OK   exact filtered               expected_ids=[1,2] actual=[1,2]

10/10 OK
```

## 3. 关键语义

### score_threshold 是严格大于

score=0.6 的 point3 在 `threshold=0.6` 时**不返回**：

```text
threshold=0.6        -> [1,2]
threshold=0.6000001  -> [1,2]
threshold=0.5999999  -> [1,2,3]
```

写 oracle 时不能用 `>=`。

### ACORN 参数

必须是 struct：

```json
{"params": {"acorn": {"enable": true, "max_selectivity": 0.4}}}
```

传 boolean：

```json
{"params": {"acorn": true}}
```

返回 400：

```text
invalid type: boolean `true`, expected struct AcornSearchParams
```

### hnsw_ef 边界

```text
hnsw_ef=0   -> 422，must be 1 or larger
hnsw_ef=-1  -> 400，expected usize
```

### exact / filtered

小集合上 exact=true 与 exact=false 返回同一组；filtered exact 与 acorn filtered 都返回 `{1,2}`。

## 4. 主流程

`--feature-probes` 现在包含：

```text
qdrant_filter_truth  33
qdrant_query_api     27
qdrant_scoring       10
total                70
```

完整运行：

```text
feature probes: 70 cases passed
```

archive：

```text
summary.json
feature_probes.json
```

## 5. 运行

```powershell
python -m vdbsmith --run-config run_config.qdrant_full.json
```

只跑 scoring probe：

```powershell
python scripts/probe_qdrant_scoring.py
```

## 6. 测试

```text
892 tests OK
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 7. 边界

- 小集合上 approximate 与 exact 没有差异，不能验证 recall；
- 还没有 quantization / on-disk / full_scan_threshold；
- ACORN 只验证参数接受和过滤结果，没有验证 strict-filter recall；
- score_threshold 只测了 COSINE 正分。
