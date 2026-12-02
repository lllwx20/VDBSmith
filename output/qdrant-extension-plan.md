# Qdrant 扩展状态与后续计划

日期：2026-11-26  
目标后端：Qdrant **1.20.2**

## 1. 当前状态

| 领域 | 状态 | 关键交付 |
| --- | --- | --- |
| P0 probe / 负向 / exact / 覆盖统计 | 完成 | surface probe、6 个负向 case、exact prefix/offset、`response_checks` / `check_skips` |
| P1 grouping | 完成（opt-in） | `/points/query/groups`、groups 摊平、group oracle；发现 Qdrant 500 panic |
| P1 facet | 完成 | exact/unfiltered、同字段 filter、跨字段 `points/count`、bool、repeatability、默认 limit、approximate 结构检查、array element multiset / nullable |
| P2 scene | Qdrant runner 完成 | create/index/upsert/profile/fuzz/drop；Qdrant variants |
| P2 schema matrix | 完成 | backend-neutral 数据层 + Qdrant 六 variant 全过 |
| P2 statefuzz | 完成 | `StateBackend` protocol、Milvus/Qdrant backend；Cosine 归一化 |
| P2 lifecycle | Qdrant 子集完成 | create/drop/insert/upsert/delete/has/list/describe/count |
| probe runtime | 完成（Qdrant probes + `ProbeContext`） | `probe_runtime.py`、Qdrant facet/surface `--config`；Milvus probes 保留为历史直连证据 |
| live smoke gate | 完成 | `scripts/smoke_qdrant.py`：base/facet/lifecycle/scene |

当前测试：**892 tests OK**；stream **90/90 + 90/90**。

## 2. 已确认的 Qdrant 问题

1. **grouping panic**（已提 issue）：Zipf 分组基数 + 小 `limit/group_size` 时 500
   `assertion left == right failed`。默认 `group_rate=0`；需要跟踪上游修复。
2. **未知 range key 被静默忽略**：`range.ge/le` 不报错但扩大过滤；adapter 已强制
   `gt/gte/lt/lte`。
3. **batch 响应形状**：实际是 `[{"points":[...]}, ...]`，已兼容。
4. **Cosine 写入归一化**：statefuzz ledger 必须保存归一化向量。
5. **未知 facet key 返回 400**，不是空结果；generator 只选已索引字段。

## 3. 后续计划

### P2 收尾

1. Qdrant probe 已接入 `ProbeContext`/`--config`；Milvus 历史 probe 不再批量改写，保留为证据脚本。
2. 文档：`FRAMEWORK.md` 已更新 Qdrant 状态；后续只需维护 [qdrant-extension-plan.md](qdrant-extension-plan.md)。
3. smoke gate 已落地：`scripts/smoke_qdrant.py`（base/facet/lifecycle/scene）。

### Facet 专项

1. ✅ array / multi-value facet：Qdrant 按元素计数，`sum(count) > points`；profile 现在保存 element multiset。
2. ✅ nullable facet：facet 不返回 null bucket；profile 单独记录 nulls，oracle 接受 null-inclusive completeness。
3. ✅ nested JSON path / UUID facet key：`meta.color`、`meta.n`、UUID payload index 已接入。
4. ✅ 任意 filtered facet 的逐 bucket `points/count` companion；array bucket 因 element multiplicity 跳过。
5. ✅ 大数据/多 segment 的 `exact=false` 观测与 tie 顺序；5000 行 / 8 segments 实测。
6. ✅ facet scheduler/coverage 权重：`DIMENSION_FACET` + facet field/exact/filter features。
7. ✅ nested object array / `items[].kind`：object-array payload index、element multiset、exact facet。

### Lifecycle 深化

1. Qdrant payload index 管理（如果 adapter 决定支持 payload index lifecycle）。
2. 并发管理、失败回滚、strict-mode 边界。
3. 把 Qdrant lifecycle 纳入 scene / long-run 组合。

### P3 查询面

1. ✅ Qdrant FTS/BM25（text index + `{"text": ...}` query）。
2. ✅ JSON/array filter 查询：RawFilter → nested match/range/is_null/values_count/index。
3. ✅ nested filter 条件（`items[].kind` 的查询谓词 + same-element nested）。
4. ✅ multi-text-field BM25 + dense hybrid（text prefetch + RRF）。
5. prefix/substring、`score_threshold`、更多 payload index 类型。
6. 更长的 data matrix / 多 collection 场景。

### 第三后端

用现有 `Adapter + Vocabulary + BackendRuntime` 契约接 Weaviate/pgvector 之一，验证扩展点不是
Qdrant 专用；新 backend 只需 adapter + runtime，不修改 generator/engine/oracle。

## 3.1 下一阶段优先级（2026-11-28）

### P0：完成当前全量验证

1. 用修复后的 `check_prefix` 重跑完整 10000 条 full workload，确认唯一 prefix 误报消失。
2. 审计 tie 相关 oracle：`offset_window`、`ordering`、group/order tie；统一用 score multiset
   或并列集合比较，而不是 id prefix。
3. 保留 grouping 作为独立 opt-in 回归，继续跟踪 Qdrant 上游 500 panic。
4. Campaign A v2 已完成：33/33 filter 真值 case，并已通过 `--feature-probes` 合入主流程
   （见 qdrant-filter-truth.md、qdrant-one-run.md）。
5. Campaign B 已完成：query-by-id / recommend / discover / context / lookup_from / prefetch+RRF /
   sample / order_by / formula / score_threshold / nested prefetch，以及负例，共 27/27，
   合入 `--feature-probes`（见 qdrant-query-api.md）。
6. Scoring probe 已完成：score_threshold 严格大于、exact、hnsw_ef、ACORN 参数，10/10
   （见 qdrant-scoring.md）。

### P1：facet 收尾

1. nested JSON / UUID facet key。
2. 任意 filtered facet 的逐 bucket `points/count` companion。
3. 大数据/多 segment 的 `exact=false` 与 tie 顺序。
4. facet scheduler / coverage 权重。

### P2：Qdrant 查询面

1. FTS/BM25：text index、token profile、BM25 query prefetch。
2. JSON/array filter 查询（当前只允许 array 存储/facet，不允许谓词）。
3. prefix/substring、`score_threshold`、更多 payload index 类型。
4. 更长 data matrix / 多 collection 场景。

### P3：lifecycle 深化

1. payload index lifecycle。
2. 并发管理、失败回滚、strict-mode 边界。
3. lifecycle 纳入 scene / long-run 组合。

### P4：第三后端

Weaviate 或 pgvector，验证 adapter + runtime 扩展点；优先选 API 简单、有 Docker 本地实例的
一个，复用同一套 oracle 和 run config。

## 4. 验证命令

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 890 tests in 16.2s
OK
```

守卫：

```powershell
python scripts/verify_stream_stability.py
python scripts/verify_random_domains.py
```

Qdrant live：

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --profile `
  --phase random --count 2000 --seed 700 --hybrid-rate 0.25 --send `
  --output-dir output/qdrant-run 1> $null

python -m vdbsmith --run-config run_config.qdrant_facet.json 1> $null
python -m vdbsmith --vdb qdrant --config qdrant_config.array.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.array.json --profile `
  --phase random --count 100 --seed 7 --facet-rate 1.0 --facet-filter-rate 0 `
  --hybrid-rate 0 --send --output-dir output/qdrant-facet-array 1> $null
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json `
  --phase random --count 30 --seed 7 --lifecycle-rate 1.0 --send `
  --output-dir output/qdrant-lifecycle 1> $null
```
