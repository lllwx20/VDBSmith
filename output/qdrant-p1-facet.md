# Qdrant P1：facet 完成报告

日期：2026-11-25  
Qdrant：**1.20.2** / `23065a0bf6857c3e5da45f6c8939cc746cc0580e`  
集合：`vdbfuzz_qdrant`（1200 points）

## 1. 实现范围

| 项 | 实现 |
| --- | --- |
| 新 kind | `QueryKind.FACET` |
| 模型 | `QuerySpec.facet = FacetRequest(field, exact, use_default_limit)`；`limit` 复用 `query.limit` |
| Vocabulary | `FacetSpec`：`endpoint/key_field/exact_field/default_limit/limit_probe_max/field_types` |
| Adapter | `POST /collections/{c}/facet`；body `key/limit/exact/filter`；`facet_payload()` 返回 `result.hits` |
| 生成器 | `--facet-rate`（默认 0）、`--facet-filter-rate`（默认 0.5）、`--facet-exact-rate`（默认 1.0）；只从 `int/string/bool` 选 key；limit 1..100，10% 省略 limit 走服务端默认 |
| Filter | 同字段 filter：profile 直接精确计算；跨字段 filter：额外请求 `points/count` 校验 bucket 总和 |
| Oracle | `facet_shape / facet_limit / facet_ordering / facet_count_exact / facet_repeatability / facet_total_count` |
| 负向 | `facet_limit_zero` 422、`facet_limit_negative` 400、`facet_unknown_field` 400 |
| Probe | 新增 [scripts/probe_qdrant_facet.py](scripts/probe_qdrant_facet.py)，报告 `output/qdrant_facet_probe.json` |
| 默认 | `facet_rate=0`，不影响已有基准 |

实测事实见 [qdrant-probe-facts.md](qdrant-probe-facts.md)。

## 2. Live 验证

### 300 条混合 workload（facet 0.5，filter 0.5，exact 1.0）

配置：[run_config.qdrant_facet.json](run_config.qdrant_facet.json)

```powershell
python -m vdbsmith --run-config run_config.qdrant_facet.json 1> $null
```

结果：

```text
count=300
failed=0
http_status={200:300}
kind_counts={facet:160, filtered_vector:63, hybrid:27, query:28, vector:22}
coverage_counts={facet:160, facet_exact:160, facet_filtered:81, ...}
response_checks=279
oracle_checks=31
check_counts={facet_repeatability:21, facet_total_count:9, hybrid:4, prefix:2, response:31, ...}
oracle_violations=0
serialization_errors=0
transport_errors=0
```

### 100 条全过滤 facet（filter 1.0，exact 1.0，oracle 1.0）

```text
count=100
failed=0
kind_counts={facet:100}
oracle_checks=100
check_counts={facet_repeatability:100, facet_total_count:100, response:100}
http_status={200:100}
oracle_violations=0
```

### 100 条 approximate facet（exact 0.0，filter 1.0，oracle 1.0）

```text
count=100
failed=0
kind_counts={facet:100}
oracle_checks=100
check_counts={facet_repeatability:100, response:100}
http_status={200:100}
oracle_violations=0
```

### 50 条默认 limit 检查

```text
facets=50
omitted limit=6
statuses={200}
```

### 100 条 facet 负向（facet 1.0，negative 0.4）

```text
count=100
failed=0
expected_rejections=35
expected_rejection_counts={
  negative:facet_limit_negative: 14,
  negative:facet_limit_zero: 7,
  negative:facet_unknown_field: 14
}
http_status={200:65, 400:28, 422:7}
```

## 3. 当前边界

- 同字段 filter：使用 `_complete_profile(..., filter_on_field=True)` + `evaluate`，精确比较每个 bucket。
- 跨字段 filter：profile 不能直接描述过滤后的子集；用 `points/count` 做总 count 检查（当所有 bucket 可见时取等号，否则只检查上界）。
- `exact=false`：只做 shape/order/limit/repeatability，不做精确 count。
- `bool` 已纳入生成与 oracle。
- `array / null / nested / UUID` 还没生成；Qdrant facet 实测：
  - bool 可用；
  - keyword array 按元素计数，`sum(count) > points`；
  - null/missing 不返回 bucket；
  - 这些需要扩展 dataset/profile 后才能精确断言。

## 4. 测试

全量（当前环境有系统 HTTP proxy，需绕过 loopback）：

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

结果：

```text
Ran 837 tests in 16.0s
OK
```

Qdrant 相关子集：

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
python scripts/run_tests.py test_adapters_qdrant test_qdrant_setup test_qdrant_oracles test_qdrant_engine test_qdrant_http test_backends
```

结果：

```text
Ran 97 tests in 2.0s
OK
```

守卫：

```powershell
python scripts/verify_stream_stability.py
python scripts/verify_random_domains.py
```

`90/90 + 90/90`，domain 全过。

## 5. 下一步

P1 facet 完成，进入 **P2 backend-neutral 迁移**：

1. `scene.py`（Qdrant scene 尚未支持）；
2. `schema_matrix.py`；
3. `statefuzz.py`；
4. `LifecycleDrawer` / lifecycle oracle；
5. probe 脚本从 Qdrant/Milvus 专属迁到 runtime/backend contract。

array/null/nested/UUID facet 作为后续 facet 专项，不与 P2 迁移混做。
