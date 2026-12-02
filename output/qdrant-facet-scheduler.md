# Qdrant facet：scheduler / coverage 权重

日期：2026-11-28

## 1. 实现

### Scheduler dimension

新增：

```text
DIMENSION_FACET = "facet"
```

并加入 `DIMENSIONS`：

- `used_dimensions` 对 `QueryKind.FACET` credit `facet`；
- `DimensionScheduler` 可以像其他 family 一样衰减/恢复 facet；
- 生成器按 `weights[DIMENSION_FACET]` 缩放 `facet_rate`；
- 权重为 0 时不再生成 facet。

### Coverage features

`query_features` 增加：

```text
facet_field:<field>
facet_exact:<true|false>
facet_filtered / facet_unfiltered
facet_default_limit / facet_explicit_limit
```

这样 facet 的 field、filter、exact、limit 形状会进入 novelty corpus，而不是所有 facet 都只算
一个 `kind:facet`。

### Engine eligibility

facet family 可用性从“只看 scalar fields”扩展为：

```text
scalar_fields + array_fields + uuid_fields + json_paths
```

因此一个只有 array/UUID/nested-JSON facet key 的 collection 也会启用 `QueryKind.FACET`。

## 2. Live 验证

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.full.json --profile `
  --phase random --count 300 --seed 9 `
  --facet-rate 1.0 --facet-filter-rate 0.5 --facet-exact-rate 0.8 `
  --hybrid-rate 0 --send --output-dir output/qdrant-facet-scheduler 1> $null
```

结果：

```text
count=300
failed=0
http_status={200:300}
kind_counts={
  facet: 100,
  filtered_vector: 128,
  query: 32,
  vector: 40
}
coverage_counts={
  facet: 100,
  facet_exact: 87,
  facet_filtered: 41,
  filtered: 201,
  nq_gt1: 21,
  offset: 35
}
retained_by_novelty=84
oracle_violations=0
violation_counts={}
```

说明：

- facet 先被充分探索到 100 次；
- facet 形状饱和后，scheduler 把权重降到 floor，预算转向其他可产生新特征的 family；
- 全程 0 failure / 0 violation。

[summary](output/qdrant-facet-scheduler/20261128T084543Z-random/summary.json)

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

- facet query 使用 `DIMENSION_FACET`；
- `facet_field` / `facet_exact` / `facet_filtered` 进入 coverage features；
- facet dimension 按 scheduler 规则衰减。

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 4. 当前边界

- facet scheduler 只根据 novelty 衰减，不区分 field 类型或 exact/approx 子空间；
- `facet_rate` 为 1 时，早期会占满预算，饱和后按权重让位；
- 若需要固定 facet 占比，可用 `--no-scheduling`。

## 5. 下一步

P1 facet 收尾：

1. nested object array / `nested` payload type；
2. 更细的 facet 子空间权重（field/exact/filter 组合）。

之后进入 Qdrant FTS/BM25、JSON/array predicate、第三后端。
