# 主流程扩展：filter recall oracle

日期：2026-12-01

## 1. 问题

原来的 `check_search_query_subset` 只检查：

```text
search 返回的 id 必须属于同一个 filter 的 query 结果
```

它不能发现漏召回：search 返回 2 个，query 有 3 个匹配，仍然算通过。

## 2. 新检查

新增：

```text
CHECK_FILTER_RECALL = "filter_recall"
```

规则：

- 只检查 `FILTERED_VECTOR` / `VECTOR`；
- companion 是同一 filter 的 `QUERY`；
- 只在 `search_params.exact=true` 时检查；
- 只在 page 足够覆盖匹配 population 时检查：

```text
len(query.rows) <= search.limit
```

- `offset` / `nq>1` / `limit=0` / 全量 query 被 cap 截断时跳过；
- 对比 id 集，报告所有 missing id 的数量和前几个。

实现位置：

- [oracles.py](src/vdbsmith/oracles.py) 的 `check_filter_recall`
- [engine.py](src/vdbsmith/engine.py) 的 `_check_search_query`

## 3. 主流程 live 验证

```powershell
python -m vdbsmith --run-config run_config.qdrant_full.json `
  --profile --count 200 --search-chaos-rate 1.0 --oracle-rate 1.0 `
  --hybrid-rate 0 --facet-rate 0 --scalar-query-rate 0 --negative-rate 0 `
  --json-array-rate 0 --fts-rate 0 --lifecycle-rate 0 --no-feature-probes `
  --output-dir output/qdrant-filter-recall
```

结果：

```text
count=200
failed=0
kind_counts={filtered_vector:155, vector:45}
oracle_checks=161
oracle_violations=0
violation_counts={}
check_counts={
  filter_recall: 108,
  search_query_subset: 108,
  filter_equivalence: 10,
  offset_window: 7,
  prefix: 36,
  response: 161
}
check_skips={empty_response:37}
http_status={200:200}
```

filter recall 实际执行了 108 次，0 violation。

## 4. 为什么没有误报

- 只对 `exact=true` 开启，避免 approximate recall 非契约；
- 只在 `len(query.rows) <= limit` 时比较，避免窄页；
- offset / nq>1 / cap 截断直接跳过；
- query companion 用的是同一 filter，不引入额外语义。

## 5. 测试

新增 oracle 测试：

- exact filtered search 漏 id -> `filter_recall` violation；
- 完整返回 -> 通过；
- approximate -> 静默；
- 窄页 -> 静默。

结果：

```text
892 tests OK
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 6. 下一步主流程扩展

1. filter recall 的 count companion（不依赖 limit 覆盖）；
2. stateful write/read-after-write；
3. Query API generator family；
4. mutation 轴扩展；
5. scheduler bug-yield 权重。
