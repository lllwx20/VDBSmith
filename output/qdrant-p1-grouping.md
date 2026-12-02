# Qdrant P1：grouping search 完成报告

日期：2026-11-25  
目标：Qdrant **1.20.2**，`vdbfuzz_qdrant`（1200 points / 30 个 `doc_id` 组 / 8 segments）

## 1. 实现范围

| 项 | 状态 |
| --- | --- |
| `GroupBySpec` | `field_key="group_by"`, `size_key="group_size"`；`supports_strict/order_by/offset=False`；`supports_batch=False`；`cross_response_stable=False`；`field_types={int,string}` |
| 请求 | `POST /collections/{c}/points/query/groups`；body 带 `query/using/limit/group_by/group_size/with_payload/filter/params` |
| 响应 | `result.groups[].hits` → `Adapter.grouped_rows()` 摊平，并把 `group id` 写回行 |
| 生成器 | 分组查询强制 nq=1；不画 strict/order_by/offset；只从 int/string 字段选 group key |
| Oracle | `group_count` / `group_size_bound` / `group_ordering` 在摊平行上检查；跨响应 `group_consistency` 暂不声明（Qdrant 会从更深的候选池建组） |
| 默认 | `group_rate=0`，不影响现有基准 |

实测事实见 [qdrant-probe-facts.md](qdrant-probe-facts.md) 的 grouping 表。

## 2. 线上验证

### 300 条 group 混合 workload

`run_config.qdrant_group.json`：`group_rate=0.6`，其余 hybrid/scalar 调低。

```text
count=300
failed=20        # 全部 server_error
bug_class_counts={server_error:20}
violation_counts={}
http_status={200:280, 500:20}
kind_counts={filtered_vector:203, query:25, vector:72}
response_checks=218
check_skips={empty_response:62, unsuccessful_response:20}
```

### 100 条纯 grouping（诊断）

`group_rate=1.0`，`oracle_rate=0`：

```text
grouped=100
status={200:76, 500:24}
violations=0
response_checks=48     # 76 个成功分组中，非空页 48；空页 28
check_skips={empty_response:28, unsuccessful_response:24}
```

- 所有成功的非空分组响应都通过了 `group_count / group_size_bound / group_ordering`；
- 24 个 500 不是 adapter/oracle 问题，而是 Qdrant 服务端 panic，见下节。

## 3. 发现的 Qdrant bug

原集合上可稳定复现：

```http
POST /collections/vdbfuzz_qdrant/points/query/groups
{
  "query": [0.1, 0.1, ... 128],
  "using": "embedding",
  "limit": 30,
  "group_by": "doc_id",
  "group_size": 2,
  "with_payload": ["doc_id"]
}
```

响应：

```json
HTTP 500
{"status":{"error":"Service internal error: ... panicked with message \"assertion `left == right` failed\\n  left: 3\\n right: 0\""}}
```

同一 vector 的普通 `points/query` 返回 200；`group_size=50` 时 `limit=34` 也返回 200；但
`group_size=2, limit=26+`、`group_size=10, limit=9+` 等组合稳定 500。进一步在**全新集合**上复现：
1200 行、30 个 `doc_id`、Zipf 权重 `1/(g+1)`、一次 upsert、8 segments；均匀分布 `i % 30`
不复现。因此触发因素是分组基数分布，不是旧 collection 的 versions。完整复现、边界表和判断依据：
[qdrant-grouping-bug.md](qdrant-grouping-bug.md)。

**处理决定**：不把 500 标成框架失败，也不私自加 `known_issue`；它作为候选上游 bug 保留。
默认 `group_rate=0`，需要分组覆盖时显式打开；关闭期间基线仍然是 0 failed。

## 4. 测试

新增/修改：

- `tests/test_adapters_qdrant.py`：groups 请求 shape、groups 响应摊平、group_by 能力位、nq=1；
- `tests/test_qdrant_oracles.py`：group_count/group_size/ordering、Qdrant 不做 ungrouped cross check、
  generator 只生成合法 group 轴；
- `GroupBySpec` 新增 `supports_batch` / `cross_response_stable` / `field_types`；
- `Adapter.grouped_rows()` 新钩子；engine 对 grouped query 使用它。

## 5. 验证命令

Qdrant 相关全量：

```powershell
python scripts/run_tests.py test_adapters_qdrant test_qdrant_setup test_qdrant_oracles test_qdrant_engine test_qdrant_http test_backends
```

当前结果：

```text
Ran 84 tests in 2.0s
OK
```

全量（含 Milvus 回归）：

```powershell
python scripts/run_tests.py
```

当前结果：

```text
Ran 824 tests in 16.0s
OK
```

守卫：

```powershell
python scripts/verify_stream_stability.py
python scripts/verify_random_domains.py
```

`90/90 + 90/90`，domain 全过。

## 6. 下一步

P1 还剩 **facet**：

- `/collections/{c}/facet`；`key/limit/filter/exact`；
- 新 `FACET` kind；`facet count` 与 `ColumnProfile.counts` 精确比较；
- 先 probe `facet` 的 limit/未知 key/exact 语义，再决定是否支持多字段。

Qdrant grouping 的 panic 应作为上游 issue 跟踪；修复版本发布后再回归同一 body。
