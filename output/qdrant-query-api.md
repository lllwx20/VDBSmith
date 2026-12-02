# Qdrant Campaign B：Query API 变体

日期：2026-12-01

## 1. 覆盖

固定 4-D 几何：

```text
1: [1,0,0,0]      2: [0,1,0,0]      3: [0,0,1,0]
4: [-1,0,0,0]     5: [.7,.7,0,0]    6: [0,0,0,1]
```

正例：

```text
query by point id
recommend（单/多 positive + negative）
discover（单/多 context pair）
context query
lookup_from（另一个 collection）
prefetch 两层 + RRF
nested prefetch + RRF
three-level prefetch + RRF
random sample（重复 10 次）
order_by（asc / desc）
formula（$score + payload rank / condition boost）
score_threshold
```

负例：

```text
lookup_from 不存在的 collection -> 404
lookup_from 不存在的 vector -> 400
不存在的 collection -> 404
错误的 using vector name -> 400
negative-only recommend -> 400
空 recommend -> 422
不存在的 point id -> 404
非法 query object -> 400
order_by 无 index / 缺字段 -> 400
```

实现：

- [qdrant_probes.py](src/vdbsmith/qdrant_probes.py) 的 `run_query_api_probe`
- 独立入口：[probe_qdrant_query_api.py](scripts/probe_qdrant_query_api.py)
- 主流程 `--feature-probes` 现在同时跑 filter truth（33）+ query API（27）

## 2. 结果

```text
OK   query by point id            expected_top=5 actual=[5,2,3]
OK   recommend positive/negative  expected_top=5 actual=[5,2,3]
OK   multi recommend              expected_top=5 actual=[5,6,3]
OK   discover target/context      expected_top=2 actual=[2,6,3]
OK   multi discover               expected_top=5 actual=[5,6]
OK   lookup_from another collection expected_top=2 actual=[2,5,3]
OK   lookup_from missing collection expected_status=404 actual=404
OK   lookup_from missing vector   expected_status=400 actual=400
OK   unknown collection           expected_status=404 actual=404
OK   bad using                    expected_status=400 actual=400
OK   negative-only recommend      expected_status=400 actual=400
OK   empty recommend              expected_status=422 actual=422
OK   missing point id             expected_status=404 actual=404
OK   invalid query object         expected_status=400 actual=400
OK   prefetch + RRF               expected_contains=[5] actual=[5,3,2]
OK   context query                nonempty actual=[5,2,3]
OK   random sample                3 ids, nonempty
OK   order_by rank asc            expected_top=1 actual=[1,2,3]
OK   order_by rank desc           expected_top=6 actual=[6,5,4]
OK   formula score + rank         expected_top=6 actual=[6,5,3]
OK   formula condition boost      expected_top=5 actual=[5,2,1]
OK   score_threshold              expected_top=5 actual=[5]
OK   order_by unindexed           expected_status=400 actual=400
OK   order_by missing             expected_status=400 actual=400
OK   nested prefetch + RRF        expected_contains=[5] actual=[2,1,5]
OK   three-level prefetch + RRF   expected_contains=[5] actual=[2,5,1]
OK   random sample repeat        10 rounds, all nonempty and unique

27/27 OK
```

说明：

- `by-id`、recommend、discover、lookup_from 的 top-1 是确定的；
- `prefetch + RRF` 有同分/rank tie，不能把 top-1 当契约；当前只断言必须包含 5；
- `context` 只要求非空，因为 context 位置的符号会产生同分；
- `random sample` 只要求返回 3 个有效 id；随机集合本身没有固定顺序；
- `order_by` 的 asc/desc 是确定顺序，分别检查 top-1 = 1 / 6；
- `formula` 用 `$score + rank`，rank 是 payload 数值；top-1 = 6；
- formula condition boost 用 `tag` 条件匹配 `a`，top-1 = 5；
- `score_threshold=0.6` 时只保留 point5；
- `order_by` 没有 range index 的字段直接 400；
- nested / three-level prefetch + RRF 可用；RRF 的并列 rank 会让返回集合变化（实测出现过 {1,2,5}、{5,6,1}），当前只断言包含 5；
- sample 连续 10 次都非空，且每次内部 id 不重复；
- negative-only recommend 的错误信息明确要求 positive vector：
  `Positive vectors should not be empty with 'average' strategy`。

## 3. 主流程

```text
feature probes: 60 cases passed
```

`summary.json`：

```json
{
  "feature_probes": {
    "suite": "qdrant_features",
    "case_count": 60,
    "failed": 0,
    "ok": true,
    "suites": [
      {"suite": "qdrant_filter_truth", "case_count": 33, "failed": 0},
      {"suite": "qdrant_query_api", "case_count": 27, "failed": 0}
    ]
  }
}
```

archive：

```text
summary.json
feature_probes.json
```

## 4. 运行

完整主流程：

```powershell
python -m vdbsmith --run-config run_config.qdrant_full.json
```

只跑 Query API probe：

```powershell
python scripts/probe_qdrant_query_api.py
```

## 5. 测试

```text
892 tests OK
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 6. 边界

- RRF / context 的 tie 顺序没有逐位置 oracle；
- `lookup_from` 只测同 schema 两个 collection；
- `discover` 的多 context 只测 2 对；
- recommend 的 negative-only 已确认是 400，但还没有跨 collection 的 negative id 组合；
- Query API 的 `formula` / `sample` / `order_by` 还没有进入本轮。

相关失败分析：[nested prefetch + RRF false positive](qdrant-query-api-false-positive.md)。
