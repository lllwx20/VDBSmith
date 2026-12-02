# Qdrant 1000 条失败归档分析

> 归档：`output/qdrant-run/20261125T031448Z-random/failures.json`
> 目标：`http://127.0.0.1:6333`，Qdrant **1.20.2**，集合 `vdbfuzz_qdrant`（1200 行）
> 运行：`random` / 1000 条 / seed 7 / `hybrid_rate=0.25` / `oracle_rate=0.1` / `--profile --send`

## 0. 结论

| 分类 | 数量 | 判定 |
| --- | --- | --- |
| `unexpected_rejection`（HTTP 400） | 278 | **框架 bug**：顶层 filter 没有包成 Qdrant 的 `Filter` 对象 |
| `wrong_result` → `filter_not_satisfied` | 45 | **框架 bug**：`>=`/`<=` 被渲染成 `ge`/`le`，Qdrant 只认 `gte`/`lte`，静默忽略后过滤变宽 |
| `wrong_result` → `search_query_subset` | 10 条 violation / 3 个 query | **框架 bug**：batch 响应是 `[{"points":[...]}]`，解析器按 list-of-lists 处理，产生 `id=None` |
| **Qdrant 服务端正确性 bug** | **0 个确认** | 400 响应是准确的；过滤逻辑本身正确 |

修复这三处后，用同一命令、同一 seed、同一 Qdrant 实例重跑：

```text
1000 条 / 1000 个 HTTP 200 / failed=0 / oracle_violations=0
kind_counts: filtered_vector=540, hybrid=80, query=188, vector=192
```

本次没有证据表明是 Qdrant 的查询结果 bug。Qdrant 侧有两个**健壮性/文档一致性**问题值得记录（见 §3），但不是错误答案。

---

## 1. 归档概况

```text
count: 1000
sent: 1000
failed: 326
bug_class: {unexpected_rejection: 278, wrong_result: 48}
http_status: {200: 722, 400: 278}
vdb_code: {0: 722, error: 278}
violation_counts: {filter_not_satisfied: 45, search_query_subset: 10}
kind_counts: {filtered_vector: 535, hybrid: 80, query: 194, vector: 191}
```

失败只落在 `filtered_vector`、`query`、`hybrid` 三个族上；`vector` 没有失败。这符合“三个 bug 都依赖 filter 或 batch 响应”的结构。

---

## 2. 三个框架根因

### 2.1 顶层 filter 缺少 `must` 包装（278 个 400）

Qdrant 的 Query API 中，`filter` 字段要求一个 **Filter 子句对象**：

```json
{"must": [{"key": "doc_id", "match": {"value": 6}}]}
```

而适配器对单个叶子条件直接发送了：

```json
{"key": "doc_id", "match": {"value": 6}}
```

Qdrant 的报错非常明确：

```text
Format error in JSON body: unknown field `key`, expected one of
`should`, `min_should`, `must`, `must_not` at line 1 column 823
```

`is_null` 叶子同理：

```text
unknown field `is_null`, expected one of `should`, `min_should`, `must`, `must_not`
```

分布：

- 272 个 `unknown field key` + 6 个 `unknown field is_null`；
- 出现在三类载体上：
  - 普通 search / scalar query 的顶层 `filter`；
  - batch `searches[].filter`（filtered_vector 的 nq>1 请求）；
  - hybrid `prefetch[].filter`。
- 归档里的 53 个 `NoneType` 不是“没有 filter”，而是分析脚本只看顶层 `body.filter`；实际 filter 在 `searches[]` 或 `prefetch[]` 里，同样是裸条件。

**修复**（`src/vdbsmith/adapters/qdrant.py`）：

- 新增 `_render_qdrant_condition()`：只负责叶子/嵌套条件；
- `render_qdrant_filter()` 在入口处检查顶层是否已经是 `must/should/must_not/min_should`，否则包成 `{"must": [condition]}`；
- search、batch search、hybrid prefetch、scalar query 共用这一个入口，避免只修主路径。

**回归测试**：

- `render_qdrant_filter(Filter(...))` 必须带 `must`；
- filtered search、scalar query、hybrid prefetch 的 body 都有断言；
- 其他 filter 组合（`ne`/`in`/`is null`/布尔树）的 shape 不受影响。

### 2.2 范围键名 `ge`/`le` 被 Qdrant 静默忽略（45 个 `filter_not_satisfied`）

框架内部规范操作符是 `ge` / `le`（与 Milvus 风格一致），但 Qdrant 的 range 字段是：

```text
gt | gte | lt | lte
```

适配器把 `ge` 原样写进 `range`：

```json
{"key": "price", "range": {"ge": 800}}
```

Qdrant 不报错，而是把未知的 `ge` 当成空 range 条件；query planning 于是把该条件视为“匹配所有”。结果是**过滤被静默放宽**，返回了不满足谓词的行，被 oracle 的 `filter_not_satisfied` 抓到：

```text
45 of 45 个 filter_not_satisfied 都含 >= 或 <=；
其中 >= 出现 37 次，<= 出现 19 次。
```

例：

```json
{"filter": {"must": [
  {"must_not": [{"key": "doc_id", "match": {"any": [3, 18]}}]},
  {"key": "doc_id", "range": {"le": 12}}
]}}
```

`le` 被忽略后，`doc_id=20` 的行也会返回。

**修复**：

```python
QDRANT_RANGE_KEYS = {"gt": "gt", "ge": "gte", "lt": "lt", "le": "lte"}
```

**回归测试**：四个操作符分别断言 `gt/gte/lt/lte`；含 `>=`/`<=` 的 filter 请求 shape 有测试。

### 2.3 batch 响应形状解析错误（10 个 `search_query_subset`）

Qdrant 1.20.2 的 `/points/query/batch` 实际响应是：

```json
{
  "result": [
    {"points": [{"id": 347, "...": "..."}]},
    {"points": [{"id": 966, "...": "..."}]}
  ],
  "status": "ok"
}
```

适配器原来只接受两种形状：`result` 是平铺的点列表，或 list-of-lists。遇到 `[{"points":[...]}, ...]` 时，它把每个 `{"points":...}` 字典当成一个 point，于是：

- `rows()` 得到 `{"id": None, ...}`；
- `check_search_query_subset` 报 `search returned ids [None]`。

这是**响应解析 bug**，不是 Qdrant 返回了错误 id。

**修复**（`QdrantAdapter._point_blocks`）：

1. 优先识别 `result` 是“每个元素都有 `points` 列表”的对象数组；
2. 继续兼容 list-of-lists（旧客户端/代理形状）；
3. 最后才按经典 search 的平铺点列表处理。

**回归测试**：同时覆盖对象数组和 list-of-lists 两种 batch 响应。

---

## 3. Qdrant 侧：哪些算 bug，哪些不算

### 3.1 不算 Qdrant bug 的部分

| 现象 | 判定 |
| --- | --- |
| 400 `unknown field key` / `is_null` | 请求确实不符合 Filter schema；Qdrant 的拒绝是**正确**的 |
| `filter` 在 `query` 省略时是否生效 | 修正 range 键后实测生效；之前“看起来被忽略”是 `ge` 非法导致的 |
| `is_null` 返回空 | 集合没有显式 `null`；Qdrant 的 `is_null` 只匹配显式 null，符合其文档 |
| batch 返回 200 但块结构不同 | 是**响应 schema 与文档片段/客户端模型**的差异，不是结果错误 |

### 3.2 Qdrant 可改进 / 值得上游反馈的问题

**A. `range` 子键的未知字段被静默忽略（校验不对称）**

同一个 Filter 结构里，顶层未知字段会被 400 拒绝：

```json
{"filter":{"key":"doc_id",...}}
→ unknown field `key`, expected ...
```

但 range 内部的未知字段会被接受并当成空条件：

```json
{"key":"price","range":{"ge":800}}
→ 200，条件被忽略，过滤变宽
```

这不算“返回错误答案”（请求本身是 malformed），但它是**危险的静默降级**：拼写错误不会失败，反而变成 match-all。建议给 Qdrant 提一个 validation 相关 issue：`range` 内的未知键应像顶层未知键一样 400，而不是默认忽略。

**B. 1.20.2 batch 响应与部分文档/客户端示例不一致**

实际响应是 `result: [{"points":[...]}, ...]`；部分文档片段和客户端模型示例使用 list-of-lists。服务端行为本身自洽，框架已兼容两种；如果要写跨版本客户端，建议以实际 OpenAPI schema 为准，并对两种形状都做解析。

> 结论：本次 1000 条中没有“Qdrant 算错/漏算/排序错”的证据。唯一可提的是
> **range 未知键静默忽略** 这个校验问题；它属于健壮性/API 设计，不是错误结果 bug。

---

## 4. 修复后的验证

命令（与归档同一配置、seed、Qdrant 实例）：

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --profile `
    --phase random --count 1000 --seed 7 --hybrid-rate 0.25 --send `
    --output-dir output/qdrant-fixed
```

summary：

```text
count: 1000
failed: 0
bug_class_counts: {}
violation_counts: {}
oracle_checks: 78
oracle_violations: 0
http_status_counts: {"200": 1000}
serialization_errors: 0
transport_errors: 0
kind_counts: {filtered_vector: 540, hybrid: 80, query: 188, vector: 192}
```

同时：

- `python scripts/run_tests.py`：**813 tests OK**；
- `verify_stream_stability.py`：**90/90 + 90/90**；
- `verify_random_domains.py`：全过。

---

## 5. 影响与后续

1. 这三个修复都是**Qdrant 适配器内部**的 wire 格式修正，不改 generator、oracle 或 Milvus 路径；全量 813 条测试和流守卫不受影响。
2. 归档里的失败不会重跑覆盖；原文件保留作为证据。修复后的 run 在 `output/qdrant-fixed/`。
3. 建议把 `range` 未知键静默忽略整理成一个小 issue / 文档注记；不要在 oracle 里为它加检查，因为这是 malformed request 的校验问题，不是查询语义。
4. 下一步可以在这个干净基线上开 group/facet/FTS/lifecycle 的 probe，而不是先扩族。
