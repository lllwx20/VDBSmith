# Qdrant 1.20.2 Query API 实测事实

> 探针：`scripts/probe_qdrant_surface.py`
> 原始报告：`output/qdrant_surface_probe.json`
> 实例：`http://127.0.0.1:6333`，Qdrant `1.20.2`（commit `23065a0`）
> 采集：临时集合 `vdbfuzz_probe_<ts>`（1 个 Cosine / Dot / Euclid 命名向量，3 个点），运行后自动删除。

| 事实 | 观测 |
| --- | --- |
| 版本 | `1.20.2` |
| 顶层 `filter` | 必须是 Filter 子句对象 `{"must":[...]}`；裸 `{"key":...}` → **400** `unknown field key, expected one of should/min_should/must/must_not` |
| range 键名 | `gt` / `gte` / `lt` / `lte`；`ge`/`le` **不报错但被忽略**（`range_ge_typo` 返回 3/3 行，正确 `gte` 返回 2/3） |
| `limit` | `-1` → 400 `expected usize`；`0` → 422 `value 0 invalid, must be 1 or larger` |
| `offset` | `-1` → 400 `expected usize` |
| 向量维度 | 错误维度 → 400 `Vector dimension error: expected dim: N, got M` |
| 未知向量名 | → 400 `Not existing vector name error` |
| 缺失集合 | → 404 `Collection ... doesn't exist!` |
| `is_null` | 只匹配**显式 null**：集合中 id 1 的 `nullable=null` 命中，id 2 缺 key **不**命中 |
| `is_empty` | 匹配显式 null 和缺失 key：id 1 和 id 2 |
| `with_vector` / `with_vectors` | 两种拼写都接受；响应 point 都出现 `vector` 字段 |
| batch 响应 | `result` 是对象数组：`[{"points":[...]}, {"points":[...]}]`，不是 list-of-lists |
| RRF | `{"query":{"rrf":{"k":2}}}` 可用；`k=0` → 422 `internal.query.rrf.k: value 0 invalid` |
| RRF score | 两个 prefetch 时 id1 在两者都 rank 0 → `1/2 + 1/2 = 1.0`；id3 都在 rank 1 → `1/3 + 1/3 = 0.6666667`（zero-based） |
| Cosine score | 降序，`[1.0, 0.0, 0.0]`（相似度） |
| Dot score | 降序，`[1.0, 0.0, 0.0]`（相似度） |
| Euclid score | **正距离、升序**，`[1.0, 1.7320508, 3.6055512]`；不属于 `similarity_metrics` |
| 认证 | `api-key` header；探针用空 key |
| 清理 | `DELETE /collections/{name}`，200 |

## facet（`/collections/{c}/facet`）

> 探针：`scripts/probe_qdrant_facet.py`，报告 `output/qdrant_facet_probe.json`。

| 事实 | 观测 |
| --- | --- |
| 请求 | `{"key":<field>, "limit":N, "exact":true, "filter":...}` |
| 响应 | `result.hits[{value,count}]`，按 count 降序 |
| `limit` | 必须是正整数；`0` → 422 `facet_request.limit`；`-1` → 400 `expected usize` |
| 默认 / 上限 | 省略 limit 默认 10；`limit=1000` 在 30 个值上返回全部 30 个（无公开上限） |
| 字段要求 | 必须有匹配的 payload index；未知/无索引 key → **400** `No appropriate index for faceting`（不是空结果） |
| `exact=true/false` | 1200 行上结果相同；生成器支持两种，`exact=false` 只做结构检查 |
| filter | 200，counts 按过滤后的子集缩小 |
| 类型 | `doc_id` int、`price` int、`category` string、`flag` bool 均可用 |
| bool | `[{"value":true,"count":...},{"value":false,...}]` |
| array | keyword array 按元素计数；`tag=["a","b"]` 使 `sum(count)` 可大于 point 数（实测 5 points → sum 6） |
| null/missing | 不返回 null bucket；显式 null 和缺失 key 都被排除 |
| tie / repeat | count 相同的 value 顺序在 5 次重复中稳定；仍不把它当契约，只做重复请求一致性检查 |
| 总 count | `sum(hits.count)` 对 scalar non-null 字段等于 `points/count(filter)`；数组字段不成立 |

## grouping（`/points/query/groups`）

| 事实 | 观测 |
| --- | --- |
| 响应 | `result.groups` 是对象数组：`{"id": <group>, "hits": [ScoredPoint...]}` |
| `limit` | 计**组数**，必须 ≥1；`0` → 422 |
| `group_size` | 每组最多点数，必须 ≥1；`0` → 422；`1000` 被接受（无公开上限，best-effort） |
| `offset` | 请求带 `offset` 仍返回 200，但结果与不带时相同 → **被静默忽略** |
| `strict_group_size` | 未定义字段，发出去也不报错，Qdrant 忽略 |
| `order_by` | 同上，忽略；组顺序按组内最佳分数降序 |
| `group_by` 未知字段 | 200，返回空 groups（不是 400） |
| 组内顺序 | hits 按 metric 分数排序（Cosine/Dot 降序） |
| 已验证集合 | 30 组 / 1200 行时，`limit=30, group_size=2` 仍 200；极小集合无 panic |
| **已知 Qdrant 1.20.2 问题** | 分组基数呈 Zipf 分布时（1200 行 / 30 组），`limit>=26,size=1/2`、`limit>=9,size=10` 等组合返回 **500 panic**：`assertion left == right failed`；同参数普通 search 200；均匀分布不复现。详见 `output/qdrant-grouping-bug.md` |

## 对框架的影响

1. `render_qdrant_filter()` 必须给叶子补 `{"must":[leaf]}`，并且递归只用条件/子过滤器两种形态；
2. range 映射必须是 `ge→gte`、`le→lte`；
3. batch 解析必须优先支持 `[{"points":...}]`，同时兼容 list-of-lists；
4. `invalid_limits=(-1, 0)` 有实测依据；
5. `is_null` 与客户端 evaluator 的“缺字段=null”不一致：数据面必须对 nullable 字段写显式 `null`，或不做 `FILTER_NULL`；
6. Euclid/Manhattan 不进 `similarity_metrics`，ordering 按升序检查；
7. RRF oracle 使用 zero-based rank，默认 k=2。

## 复现

```powershell
python scripts/probe_qdrant_surface.py
# 远程实例
python scripts/probe_qdrant_surface.py --target http://host:6333 --api-key <key>
```
