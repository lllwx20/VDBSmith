# Qdrant P0 完成报告（探针 / 负向 / exact / 覆盖统计）

日期：2026-11-25  
目标：Qdrant **1.20.2**，`http://127.0.0.1:6333`，集合 `vdbfuzz_qdrant`（1200 行）

## 1. 结论

P0 四项全部落地并 live 验证：

| 项 | 结果 |
| --- | --- |
| Qdrant surface probe | `scripts/probe_qdrant_surface.py`，报告 `output/qdrant_surface_probe.json` |
| 实测事实 | `output/qdrant-probe-facts.md`：filter 包装、`gt/gte/lt/lte`、batch 形状、limit 0/-1、is_null/is_empty、with_vector、RRF、score 方向 |
| Qdrant 负向矩阵 | 6 个 case：limit 0/-1、offset -1、错误维度、RRF k=0、缺失集合；300 条 live：55 expected、0 failed |
| exact 模式 | `params.exact=true` 时 prefix/offset_window 真正执行；400 条 live：prefix 105、offset_window 15、0 violation |
| 覆盖统计 | summary 新增 `response_checks`、`check_skips`；不再把“没检查”伪装成“检查通过” |
| 回归 | **819 tests OK**；stream 90/90 + 90/90；domain 守卫全过 |

## 2. Probe 关键事实

完整表见 [qdrant-probe-facts.md](qdrant-probe-facts.md)。最重要的几条：

- 顶层 `filter` 必须是 `{"must":[...]}`；裸 `{"key":...}` → 400。
- range 键是 `gt/gte/lt/lte`；`ge`/`le` **不报错但被忽略**（危险静默）。
- `limit=-1` → 400；`limit=0` → 422；`offset=-1` → 400。
- batch 响应：`result = [{"points":[...]}, ...]`。
- `is_null` 只匹配显式 null；`is_empty` 才匹配缺失 key。
- `with_vector` 与 `with_vectors` 都接受。
- RRF zero-based，`k=0` → 422；Cosine/Dot 降序，Euclid 正距离升序。

## 3. 负向矩阵

`Vocabulary` 新增 `negative_cases`，`NegativeCase` 新增 `expected_status` /
`expected_message`；`QuerySpec` 新增可选 `expected_status` / `expected_message`（默认不进入
query_id）。Milvus 继续使用默认表，Qdrant 使用自己的 HTTP 状态表。

300 条 `--negative-rate 0.4` live：

```text
count=300
failed=0
expected_rejections=55
expected_rejection_counts:
  limit_negative 9
  limit_zero 9
  offset_negative 13
  rrf_k_zero 16
  unknown_collection 4
  wrong_dimension 4
http_status_counts: {200:245, 400:26, 404:4, 422:25}
bug_class_counts: {expected_negative:55}
```

## 4. exact 模式

`search_params={"exact": true}` 时：

- `check_prefix` / `check_offset_window` 不再因为 `topk_prefix_stable=False`、
  `offset_window_stable=False` 而沉默；
- `companion_for` 在无服务端 offset 上限时用 probe budget 作为 exact 页的窗口边界；
- 非 exact 查询仍保持沉默，不把 HNSW 的近似 pagination 当 bug。

400 条 `run_config.qdrant_exact.json` live：

```text
count=400
failed=0
response_checks=321
check_skips={empty_response:79}
oracle_checks=255
oracle_violations=0
check_counts={offset_window:15, prefix:105, response:255, search_query_subset:135}
http_status_counts={200:400}
```

非 exact 的 1000 条基准：

```text
count=1000
failed=0
oracle_violations=0
response_checks=799
check_skips={empty_response:201}
check_counts={hybrid:9, offset_window:1, prefix:28, response:79, search_query_subset:41}
```

`prefix:28` / `offset_window:1` 是“发送了 companion 但检查因近似索引沉默”的计数；exact 模式才
把它们变成真实覆盖。后续若要更严格，可让 `_check_legacy` 在不可判定时直接不建 companion。

## 5. 代码与测试

- `src/vdbsmith/adapters/qdrant.py`
  - filter leaf 包 `must`；range `ge→gte`、`le→lte`；
  - batch 响应支持 `[{"points":...}]` 和 list-of-lists；
  - Qdrant 负向 case 表；`invalid_limits=(-1,0)`。
- `src/vdbsmith/models.py`
  - `expected_status` / `expected_message` 可选字段。
- `src/vdbsmith/negatives.py`
  - `NegativeCase` 支持 HTTP 状态/消息；`Vocabulary.negative_cases` 后端表。
- `src/vdbsmith/engine.py`
  - 负向判定支持 status+message；`response_checks` / `check_skips`。
- `src/vdbsmith/oracles.py`
  - exact 模式打开 prefix/offset_window；exact 页 companion 窗口。
- `src/vdbsmith/runlog.py`
  - `response_checks`、`check_skips` 进 summary。
- `scripts/probe_qdrant_surface.py`、`output/qdrant_surface_probe.json`、`output/qdrant-probe-facts.md`。

## 6. 下一步（P1）

按既定顺序：

1. grouping search（`/points/query/groups`，capability flags + group oracle）；
2. facet（新 `FACET` kind，`facet count` == profile counts）；
3. FTS（Qdrant ≥1.20 text index + BM25，客户端 token profile）；
4. 再迁移 scene / schema_matrix / statefuzz。

P0 的 probe/facts 应作为这些族的先行证据：没有 probe 输出，不写 oracle。
