# Qdrant：一次运行跑完整流程

日期：2026-11-30

## 1. 合并形式

以前 feature probes 是独立脚本：

```text
python scripts/probe_qdrant_filter_truth.py
python -m vdbsmith --run-config ...
```

现在主流程多了一个 backend hook：

```text
BackendRuntime.feature_probes
```

CLI/run config 增加：

```text
--feature-probes / --no-feature-probes
feature_probes: true
```

一次 `python -m vdbsmith ...` 会：

1. 解析 Qdrant config；
2. 运行 native feature probes（filter truth + Query API + scoring）；
3. 运行 stateful write/read stage；
4. 运行正常 fuzz workload；
5. 在 `summary.json` 写入 `feature_probes` / `stateful` 报告；
6. 在同一个 run 目录写 `feature_probes.json` / `stateful.json`。

probe 使用独立的临时 collection，跑完即删；stateful 使用独立的
`vdbfuzz_qdrant_state`，不影响主 fuzz collection。

## 2. 全量配置

[qdrant_config.full.json](qdrant_config.full.json) 现在包含：

```text
两个 dense vector：embedding(128/COSINE), image_dense(32/DOT)
scalar：doc_id, price, category, note(nullable)
text：title
JSON：meta + meta.color/meta.n
UUID：owner_uuid
array：tags, nums
object array：items[] {kind, n}
```

[run_config.qdrant_full.json](run_config.qdrant_full.json) 打开：

```text
facet_rate / facet_filter_rate / facet_exact_rate
hybrid_rate（dense + BM25 text）
fts_rate
json_array_rate
scalar_query_rate
negative_rate
selectivity_rate
expr_equiv_rate
search_chaos_rate
lifecycle_rate
feature_probes: true
```

## 3. 验证结果

用 100 条 no-send 验证完整链路：

```text
feature probes: 70 cases passed
stateful stage: operations=20 checks=21 queries=20 alive=103
100 queries run, 0 failed
```

summary：

```text
kind_counts={
  facet: 19,
  filtered_vector: 39,
  fts: 4,
  hybrid: 16,
  lifecycle: 2,
  query: 15,
  vector: 5
}

coverage_counts={
  facet: 19, facet_exact: 13, facet_filtered: 13,
  filter_equivalence: 2, filtered: 71,
  hybrid_subrequests: 16, json_array_filter: 11,
  negative: 7, nq_gt1: 8, offset: 5,
  search_chaos: 4, selectivity: 23
}

feature_probes={
  suite: qdrant_features,
  case_count: 70,
  failed: 0,
  ok: true,
  suites: [qdrant_filter_truth 33, qdrant_query_api 27, qdrant_scoring 10]
}

stateful={
  ok: true,
  config: qdrant_config.state.json,
  result: {operations: 20, workers: 2, conflict_every: 5, checks: 21, queries: 20, alive: 103}
}

oracle_violations=0
violation_counts={}
serialization_errors=0
transport_errors=0
```

archive（这次 dry run 用了 `--no-errors-only`；现在 full config 默认 `errors_only: true` 且
`quiet: true`，干净运行时只写 summary / feature_probes / stateful）：

```text
output/qdrant-all-dry/20261130T031356Z-random/
  summary.json
  outcomes.json       # 仅 --no-errors-only 时存在
  feature_probes.json
  stateful.json
```

## 4. 跑完整全量

`run_config.qdrant_full.json` 已设置：

```json
"errors_only": true,
"quiet": true
```

所以默认只归档失败、不把全部 outcome 打到 stdout。需要调试时：

```text
--no-errors-only  # 归档全部 outcomes.json
--no-quiet        # 打印完整 outcome JSON
```

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"

python -m vdbsmith --run-config run_config.qdrant_full.json
```

冒烟版：

```powershell
python -m vdbsmith --run-config run_config.qdrant_full.json `
  --count 100 `
  --output-dir output/qdrant-full-smoke
```

## 5. 当前覆盖边界

一次主流程覆盖：

```text
dense / filtered / scalar / nq / offset
dense + BM25 hybrid
facet：scalar / array / null / nested JSON / UUID / object array
JSON/array filters
BM25 FTS
lifecycle 子集
filter truth table（33）+ Query API probe（27）+ scoring probe（10）
```

仍不在主 fuzz 生成器中、只在固定 probe 中：

```text
geo / datetime / tokenizer 组合
should / min_should / must_not（truth probe 使用）
phrase_matching 配置
```

grouping 仍因已知上游 panic 保持 opt-in。

## 6. 测试

```text
892 tests OK
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```
