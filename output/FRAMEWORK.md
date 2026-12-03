# VDBFuzz querygen-framework：能力与路线图

> **这是本仓库唯一的能力 / 实测 / 扩展计划文档。**
> 2026-10-27 建立，合并并**替代**以下五份文件（均已删除）：
> `output/search_surface.md`、`output/p2_plan.md`、`output/m1_support_matrix.md`、
> `output/m2_search_agg_support_matrix.md`、`output/next_steps.md`。
>
> **更新规则**：框架能力、实测事实、扩展计划、已知问题的任何变化，都在本文件里改，
> 不再新建同类 md。三类内容保持独立、不并入本文件：
> 1. **issue / 复现草稿**：`output/issue_*.md`、`output/scene_capture_selfcompiled.md`；
> 2. **探针原始证据**：`output/*_probe*.txt`、`output/m1_bisect_1805.txt`；
> 3. **会话交接**：`CONVERSATION_HANDOFF.md`（跨会话上下文，不是能力文档）。
>
> 证据约定：本文件里的“实测”均指对 `http://172.29.7.236:19530`（Milvus v3.0.3，REST v2）
> 的只读探测，脚本在 `scripts/`，原始输出在 `output/`。源码结论来自 `.research/milvus-rest/`
> （tag `v3.0.3` 的 `internal/distributed/proxy/httpserver/`）。
>
> **2026-12-02 重构注记**：运行时 oracle 已全部移除；§3 的实测事实和 §4/§5 的历史记录里仍会出现
> “oracle / companion”字样，它们只作为当时的设计依据，不再由 fuzz 主循环执行。当前能力以 §0/§1/§2 为准。

---

## 0. 一页速览

| 项 | 现状（2026-10-27） |
| --- | --- |
| 定位 | 面向向量数据库 **REST 查询面**的黑盒随机查询生成 + 已发队列变异 fuzz 框架（无运行时 oracle） |
| 后端 | Milvus REST v2（3.0.3 实测）+ **Qdrant 1.20.2**；`Vocabulary` + `Adapter` + `BackendRuntime` 可插拔 |
| 查询族 | Milvus **7 个**：vector / filtered_vector / query / hybrid / **search_agg** / **fts** / **analyzer**；Qdrant：vector / filtered_vector / query / hybrid / **facet** / lifecycle 子集 |
| 可选轴 | grouping、query 聚合、exprParams 模板、range、offset、nq>1、limit 天花板、searchParams、analyzer 的 detail/hash、**负向探针**、**选择性带**、**文本谓词**、facet filter/exact/repeat |
| 过滤器语法 | Milvus：comparison / in / not in / like / is null / and / or / not；外挂 `TEXT_MATCH` / `PHRASE_MATCH`；Qdrant：comparison / in / is null / and / or / not（无 LIKE） |
| 可调度维度 | Milvus **19 个**；Qdrant 沿用同一组维度的可用子集 |
| 变异规则 | **16 条** companion-derived 规则（filter rewrite / template literal / 窗口 / 跨端点 / analyzer / FTS / 通用） |
| 测试 | **751 OK**（`python scripts\run_tests.py`，2026-12-02 重构后） |
| 守卫 | `verify_stream_stability.py` generation 90/90；mutation 守卫仍覆盖旧 axis 路径；`verify_random_domains.py` 全过（含 analyzer/FTS 域） |
| 目标集合 | Milvus：`vdbfuzz_1026` / `vdbfuzz_m1_full` 等；Qdrant：`vdbfuzz_qdrant`（1200 行，2 个 named vector，3 个 scalar） |
| 大规模实跑 | Milvus 2000 条全族等；Qdrant 2000 条基础（0 失败）、300 条 facet（0 失败）、grouping opt-in（已知上游 panic）、lifecycle 30 条（0 失败） |
| 下一步 | P2 收尾（probe runtime / docs / smoke gate）；Qdrant facet array/null/nested；Qdrant FTS/BM25；第三后端 |

**一句话**：框架已经从“Milvus 专用”扩展为 **adapter + vocabulary + runtime 双后端**；Qdrant 的查询面、
facet、scene、schema matrix、statefuzz 和 lifecycle 子集均已 live 验证，剩余主要是 facet 数据形态、
FTS/JSON 查询面和第三后端。

## 0.1 Qdrant 1.20.2 扩展状态（2026-11-26）

| 项 | 状态 |
| --- | --- |
| P0 probe / 负向 / exact / 覆盖统计 | 完成 |
| P1 grouping | 完成、opt-in；发现 Qdrant 500 panic |
| P1 facet | exact、filter、bool、repeatability、default limit、approximate 结构检查；array element multiset / nullable / nested JSON path / UUID |
| P2 scene | Qdrant runner：create/index/upsert/profile/fuzz/drop |
| P2 schema matrix | 六 variant live 全过 |
| P2 statefuzz | `StateBackend` + Qdrant backend；Cosine 归一化 |
| P2 lifecycle | create/drop/insert/upsert/delete/has/list/describe/count |
| P3 FTS/BM25 | Qdrant 1.20 text index + `{"text": ...}` query；100 条 live 0 失败 |
| P3 JSON/array filter | RawFilter → nested match/range/is_null/values_count/index；200 条 live 0 失败 |
| P3 nested filter | `items[].kind` + same-element nested filter；100 条 live 0 失败 |
| P3 hybrid text | BM25 text prefetch + dense RRF；100 条 live 0 失败 |
| P3 Query API | by-id / recommend / discover / context / lookup_from / prefetch+RRF / sample / order_by / formula；27 个 probe |
| P3 scoring | score_threshold / exact / hnsw_ef / ACORN；10 个 probe |
| P3 main-flow recall | exact filtered search ↔ query id-set recall；主流程 108 次 live，0 violation |
| P3 stateful stage | `--stateful-ops` + `--stateful-queries` + 2 writers；20 writes / 20 generated reads / conflict round，0 violation |
| probe runtime | `ProbeContext` + `probe_runtime.py`；Qdrant facet/surface 支持 `--config` |
| live smoke gate | `scripts/smoke_qdrant.py`：base/facet/lifecycle/scene 四步 |

Qdrant 详细报告：

- [P0](qdrant-p0-report.md)
- [P1 grouping](qdrant-p1-grouping.md)
- [P1 facet](qdrant-p1-facet.md)
- [facet array/null](qdrant-facet-array.md)
- [facet nested/UUID](qdrant-facet-nested.md)
- [filtered bucket counts](qdrant-facet-buckets.md)
- [large / exact=false / tie](qdrant-facet-large.md)
- [object-array facet](qdrant-facet-object-array.md)
- [FTS/BM25](qdrant-fts.md)
- [JSON/array filter](qdrant-json-filters.md)
- [nested filter](qdrant-nested-filters.md)
- [hybrid text](qdrant-hybrid-text.md)
- [filter truth table](qdrant-filter-truth.md)
- [one-run full matrix](qdrant-one-run.md)
- [Query API variants](qdrant-query-api.md)
- [scoring boundaries](qdrant-scoring.md)
- [main-flow filter recall](qdrant-filter-recall.md)
- [stateful stage](qdrant-stateful.md)
- [P2 scene](qdrant-p2-scene.md)
- [P2 schema matrix](qdrant-p2-schema-matrix.md)
- [P2 statefuzz](qdrant-p2-statefuzz.md)
- [P2 lifecycle](qdrant-p2-lifecycle.md)
- [扩展计划](qdrant-extension-plan.md)

已知问题：

- grouping 在 Zipf 分组基数 + 小参数下 500 panic（issue 已提交，默认 `group_rate=0`）；
- 未知 range key 被 Qdrant 静默忽略，adapter 已强制 `gte/lte`；
- Qdrant Cosine 向量写入后归一化，statefuzz ledger 已同步。

---

## 1. 架构

```
cli.py ──► runconfig.py
   │
   ├─ milvus_setup.py（--prepare / --profile：建表、灌数、画像）
   └─ engine.FuzzEngine
          ├─ generator.QueryGenerator ──► axes.py（确定性 phase）
          │        └─ randomgen.py（random phase 的取值域 + 18 维度）
          ├─ adapters.base.Vocabulary ◄── adapters.milvus.MilvusAdapter
          ├─ executor.HttpExecutor
          ├─ mutations.py / transforms.py（16 条 companion-derived 变异规则）
          ├─ feedback.py（特征、新颖性、DimensionScheduler）
          ├─ queue.py（已发查询 FIFO 队列）
          └─ runlog.py（summary / index / failures 归档）
```

| 模块 | 职责 |
| --- | --- |
| `models.py` | 后端无关的查询表示：`QueryKind`、`Phase`、过滤 AST、聚合规格、`QuerySpec`、`Request` |
| `adapters/base.py` | `Vocabulary`（后端的查询面）+ 9 个 spec + 注册表 + `bound_search_params` |
| `adapters/milvus.py` | Milvus wire 格式：body、转义表、模板渲染、`rows()` / `payload()` |
| `axes.py` | 确定性 phase 的取值域（limit / vector / filter / metric / text） |
| `randomgen.py` | random phase 的独立取值域与家族抽签；18 个可调度维度 |
| `generator.py` | 编排、mutation、`query_id`（内容派生） |
| `engine.py` | 60/40 运行循环、队列记录、调度器反馈、失败归因 |
| `mutations.py` / `transforms.py` | companion-derived 变异规则与纯变换 |\n| `queue.py` | 已发查询 FIFO 队列；未来指标加权的唯一选择点 |
| `feedback.py` | 特征签名、新颖性跟踪、维度衰减 |
| `runlog.py` | 归档：`summary.json`、`index.md`、`failures.json` |
| `state.py` | 目标集合画像：行数、标量字段、列值/计数、向量度量 |
| `milvus_setup.py` | 建表/灌数/画像（`--prepare`、`--profile`） |

**三条跨模块契约**（改任何族都必须守住）：

1. **`query_id` 由内容派生**：`QuerySpec.identity()` 去掉 provenance 与未设置的 `_OPTIONAL_IDENTITY` 字段；
   新增可选字段必须同时改 `verify_stream_stability.py` 的冻结清单与 `tests/test_models.py`。
2. **独立 RNG 流**：每个家族（group/hybrid/query_agg/expr_params/search_agg）有专属 `random.Random`，
   `rate=0` 时**一次值都不消耗**，所以开一族不会推动另一族或 legacy 流。
3. **measured facts only**：变异规则只保留已实测的 wire 合法性守卫；没有证据的语义不写进生成端。

---

## 2. 现有能力

### 2.1 七个查询族

| kind | 端点 | wire 要点 | 生成开关（默认） | 可用的 mutation 规则 | 证据 |
| --- | --- | --- | --- | --- | --- |
| `VECTOR` | `POST /entities/search` | `data` + `annsField` + `limit` + `searchParams.metric_type` | 始终可生成 | 中（ordering/row_count/prefix(仅精确索引)/offset_window） | `probe_milvus_invariants.py` |
| `FILTERED_VECTOR` | 同上 | + `filter`（可 `exprParams` 模板） | 有标量字段即开 | 中强（filter 逐行求值 + 上述） | `probe_milvus_escapes.py` |
| `QUERY` | `POST /entities/query` | `filter` + `limit`（0 = 全部）+ `offset`；带 `groupByFields`/聚合/`orderByFields` 时是聚合族 | `--scalar-query-rate`（0.2） | 强（分组计数/求和可精确重算） | `m2_query_agg_probe.txt` |
| `HYBRID` | `POST /entities/hybrid_search` | `search[]` 子请求 + `rerank`（rrf/weighted）；子请求可发文本给 BM25 场 | `--hybrid-rate`（0；需 ≥2 个向量源） | 最强（RRF/weighted 逐行精确复算） | `m1_hybrid*_probe.txt` |
| `SEARCH_AGG` | `POST /entities/search` | + `searchAggregation`（`fields/size/metrics/order/topHits/subAggregation`） | `--search-agg-rate`（0） | 强（桶内算术 + 跨端点精确重算） | `m2_search_agg_probe.txt` |
| `FTS` | `POST /entities/search` | `data=[text]` + `annsField`=BM25 稀疏场 + `metric_type=BM25` | `--fts-rate`（0；需文本源） | 强（token 索引 containment/count/set/order + offset 窗口） | `m2_fts_probe.txt`、`m2_text_profile_probe.txt` |
| `ANALYZER` | `POST /common/run_analyzer` | `text[]` + `fieldName` 或 `analyzerParams`（字符串 JSON）+ `withDetail`/`withHash` | `--analyzer-rate`（0） | 中（token 形状/字节偏移/开关等价/重复性） | `m2_analyzer_probe.txt` |

### 2.2 检索轴（挂在族上，不是新 kind）

| 轴 | 出现处 | 关键规则 | 生成方式 |
| --- | --- | --- | --- |
| **grouping search** | `search` body | `groupingField`/`groupSize`(≤10)/`strictGroupSize`/`orderByFields`；`limit` 计组、`offset` 跳组；**与 range 互斥**（1100） | `--group-rate`（0） |
| **query 聚合** | `query` body | `groupByFields` + `outputFields` 聚合表达式 + `orderByFields`；`limit` 计组；`count(*)`+其他聚合不可分页（必须 `limit=0`） | `--query-agg-rate`（0，仅作用于 QUERY） |
| **exprParams 模板** | 任意 filter | `{name}` 只能出现在比较右值 / `in` 列表 / `like` 模式；类型绑定不做表达式解析 | `--expr-param-rate`（0） |
| **range** | `searchParams` | `radius`/`range_filter`，按 metric 派生有序对；反向对由 `--reversed-range-rate`（0）单独开启 | 池内抽 + 派生 |
| **offset** | `search`/`query` | `offset+limit ≤ 16384`；分组时按组 | `offset_rate`（0.2） |
| **nq>1** | `search`/`query` | 响应为连续块；range 时块大小不可推导 | `nq_rate`（0.15） |
| **limit 天花板** | 所有 | `[1, 16384]`；围绕真实行数 ±1 | 内置 |
| **searchParams 池** | `search`/`hybrid` 子请求 | `ef`/`nprobe`/`search_list`/`level`/`refine_k`/`ignore_growing`/`nonsense_param`；`ef ≥ limit+offset`、`refine_k ≥ 1` 由 `bound_search_params` 兜底 | 每 query 抽 0–3 个 |
| **analyzer detail/hash** | `ANALYZER` | `withDetail` 加 offset/position、`withHash` 加 hash；两者都不能改变 token 序列 | 每次各抽 0/1（`--analyzer-rate` 开启后） |

### 2.3 过滤器语法

- 叶子：`==`/`!=`/`>`/`>=`/`<`/`<=`、`in`/`not in`、`like`（`%`/`_`）、`is null`/`is not null`
- 组合：`and`/`or`/`not`，随机树最多 4 个叶子、深度 3
- 字面量：75% 取自画像（真实值或邻近值），其余走边界池（空串、引号、反斜杠、换行、`\x07`、中文、`%`/`_`）
- 转义：`MILVUS_STRING_ESCAPES` 只发服务端认识的短转义与 `\uXXXX`（`\/`、`\0`、尾部裸反斜杠都会被拒）
- 模板：可绑定的叶子 = comparison / in / like（`is null` 无字面量，不可绑）

### 2.4 变异规则（16 条）

运行时不再做自一致性检查。旧 companion 请求的 delta 被提取为纯变换（`transforms.py`），再由
`mutations.py` 包装成规则；规则只保留 wire 合法性守卫，去掉“两次响应可比较”这类 oracle 专用门槛。

**语义等价型**

| 规则 | 变化 |
| --- | --- |
| `filter_rewrite` | 用等价 AST 重写 filter（双重否定、交换律、De Morgan、IN 展开、flatten） |
| `template_to_literal` | 去掉 `filter_template`，同一 filter 以字面量重发 |
| `analyzer_toggle_detail` / `analyzer_toggle_hash` | 翻转 analyzer 输出标志，不改文本 |

**窗口 / 形状 / 跨端点型**

| 规则 | 变化 |
| --- | --- |
| `limit_decrement` | 普通行查询 `limit-1` |
| `unpaginate` | 去掉 `offset`，`limit` 扩到原窗口 |
| `group_unpaginate` | 分组 search 的窗口操作 |
| `ungroup` | 去分组，`limit *= group_size` |
| `query_group_unpaginate` | 分组 scalar query 的窗口操作（不要求 `order_by`） |
| `search_to_query` | filtered search 的 scalar-query 孪生，`limit=0` |
| `hybrid_collapse` | 取一个 dense hybrid 子请求变成普通 vector search |
| `search_agg_to_query_agg` | faceted search 变成同 grouping 的 `/entities/query` 聚合 |
| `fts_unpaginate` | BM25 去 offset |
| `fts_to_text_match` | BM25 改写成同文本的 `TEXT_MATCH` scalar query |

**通用兜底**

| 规则 | 变化 |
| --- | --- |
| `vector_perturb` | 改一个向量坐标 |
| `filter_redraw` | 从画像 scalar 域重画 filter 叶子 |

规则由独立 `seed:mutation` 流选择；子代经 `QueryGenerator.finalize()` 重算 `query_id` 并写
`parent_id`。engine 在发送前用 adapter 序列化验证子代，失败则换规则/回退 fresh；`summary.json`
记录 `generation_counts`、`mutation_rule_counts`、`mutation_fallbacks` 与 `sent_queue`。

**负向探针不参与变异**：它的预期拒绝绑定在精确的非法形状上（例如 hybrid 请求的 `rrf.k=0`），
一旦被 collapsed/去掉 rerank/改 limit，旧的 `negative` 与 `expected_status` 就不再成立。
负向探针仍会入队（它确实发送过），但 `SentQueryQueue.choose()` 会跳过它，
`MutationRegistry.mutate()` 也会拒绝它作为第二道保护。

### 2.5 生成与调度

- **四个 phase**：`valid` / `boundary` / `invalid`（确定性取值域）+ `random`（自画，不碰 axes）
- **mutation**：主循环按 `--mutate-rate`（默认 0.4）从 `SentQueryQueue` 取一条已发查询，
  用 `mutations.py` 的 companion-derived 规则变异；规则不适用/序列化失败则回退 fresh。
  `generator.mutate()` 的旧单轴路径保留给确定性 phase 的兼容测试，fuzz 主循环不再使用
- **19 个维度**：`filter_tree`、`filter_like`、`filter_in`、`filter_null`、`offset`、`nq`、
  `limit_ceiling`、`params`、`query`、`group_by`、`hybrid`、`query_agg`、`expr_params`、`search_agg`、
  `analyzer`、`fts`、`negative`、`selectivity`、`text_match`
- **调度器**：某维度连续 25 次采样没有“新特征/新边”产出 → 权重 ×0.5（下限 0.05）；有产出即恢复 1.0。
  **注意**：这会让长跑（≥2000 条）的实际族占比低于配置的名义占比（实测 hybrid 名义 6.8%、2000 条时 3.5%）；
  单族实跑可加 `--no-scheduling` 固定权重（2026-10-27 加入），`--analyzer-rate 1` 的 300 条即用此法
- **覆盖信号**：特征签名（kind/phase/metric/filter 形状/各轴/聚合/faceted/analyzer/FTS/negative/selectivity 形态）+ `vdb_code:<n>`;
  `--coverage-file` 可注入外部边覆盖

### 2.6 数据与部署

| 项 | 现状 |
| --- | --- |
| 目标集合 | `vdbfuzz_1026`（当前主用）与 `vdbfuzz_m1_full`，同构：1200 行；`vdbfuzz_p2_fts` 为 TEXT_MATCH 专用（§3.11）；**`vdbfuzz_m4`** 为 M4 fresh 专用（1200 行，仅 embedding + 双 `enable_match` 文本场，无 `image_dense`） |
| schema | `id` Int64 PK；`embedding` FloatVector 128 COSINE AUTOINDEX；`image_dense` FloatVector 32 IP；`text` VarChar(512)+**standard** analyzer → `text_sparse` SparseFloatVector(BM25 函数场)；`doc_id` Int64（30 组，最大 264）；`price` Int64；`category` VarChar(128)（13 组，最大 324） |
| 建表/灌数 | `scripts/prepare_m1_collections.py` + `milvus_config_*.json`（`--prepare`）；`scripts/prepare_fts_collection.py --reset` + `milvus_config_fts.json` |
| 画像 | `--profile`：行数用 `count(*)` 校准（统计值可能因删除/覆盖而偏高）、每列取值与频次（供精确组大小与 filter 取值）；文本字段再用 `run_analyzer` 建 token→ids 索引（§3.11），FTS 生成端的 df/limit 依赖它 |
| 其它集合 | `vdbfuzz_m1_grouping`（偏斜分组）、`vdbfuzz_m1_hybrid`（多向量+BM25）、`vdbfuzz_demo`、`vdbfuzz_p2_fts`（双 analyzer + enable_match） |

### 2.7 运行与归档

- **运行配置**：`--run-config FILE`（JSON），优先级 **显式 flag > 配置文件 > 内置默认**
  - 可配置键：`vdb`、`config`、`collection`、`vector_field`、`dimension`、`metric`、`scalar_fields`、
    `output_fields`、`search_params`、`phase`、`count`、`seed`、`target`、`send`、`profile`、
    `coverage_file`、`output_dir`、`errors_only`、`scheduling`、`row_count`、`mutate_rate`、
    `queue_size`、`scalar_query_rate`、`query_agg_rate`、`expr_param_rate`、`search_agg_rate`、
    `analyzer_rate`、`fts_rate`、`negative_rate`、`selectivity_rate`、`text_match_rate`、`group_rate`、
    `hybrid_rate`、`reversed_range_rate`
  - 旧键 `oracle_rate` / `expr_equiv_rate` 已删除；保留它们的旧配置会以“unknown run-config key”退出码 2
  - 已知键打错/比例越界/phase 非法 → 退出码 2
- **现成配置**：`run_config.example.json`（混合 Milvus 负载）、
  `run_config.search_chaos_combo_m4.json`（全族 + chaos）、`run_config.analyzer_m4.json`、
  `run_config.search_agg_m4.json`、`run_config.query_agg_m4.json`、`run_config.fts_m4.json`、
  `run_config.textmatch.json`、`run_config.qdrant_full.json` 等；均已迁移到 `mutate_rate`/`queue_size`
- **归档**：`output/<dir>/<timestamp>-<phase>/`，含 `summary.json`、`failures.json`（仅失败）；
  父目录有自动汇总 `index.md`
- **summary 关键字段**：`summary_schema`、`count`、`sent`、`failed`、`archived`、`kind_counts`、
  `vdb_code_counts`、`generation_counts`、`mutation_rule_counts`、`mutation_fallbacks`、`sent_queue`、
  `expected_rejections`、`bug_class_counts`、`unexpected_acceptances`、`known_issue_counts`、
  `known_issues`、`report_known_issues`、`selectivity_counts`、`text_match_rate`、
  `latency_ms`、`retained_by_novelty`、各 rate、`mutate_rate`、`queue_size`、`scheduling`、
  `row_count(_reported/_source)`、`profiled_columns`、`text_fields_profiled`、`text_tokens`
- **失败分类**：`failed` = 传输错误 / 序列化错误 / 非 0 `vdb_code` /
  `unexpected_acceptance` / `server_error` / `unparseable_response`；
  `expected_rejections` 是“请求本身退化 / 已裁决的服务端行为 / 负向探针的预期拒绝”的归因，
  目前包括无谓词的 `limit=0` 标量查询、空结果集 `avg`，以及 `negative:<case>`；
  `known_issue_counts` 单独记录已经提过 issue 且上游已修复的演示
  （`hybrid_empty_result_1805`、`query_negative_limit_accepted`），默认不计入 `failed`；
  `--report-known-issues` 可把它们重新计为失败，用于验证新构建是否真的修复

### 2.8 工程保障

| 项 | 内容 |
| --- | --- |
| 测试 | **751 OK**（models / adapters / generator / mutations / transforms / queue / engine / executor / expressions / feedback / runlog / scheduling / properties / cli_and_setup / runconfig / profiling） |
| 流守卫 | `scripts/verify_stream_stability.py`：与冻结实现对比 5 状态 × 6 seed × 3 phase；generation 90/90，mutation 90/90（旧 axis 路径，兼容性守卫） |
| 域守卫 | `scripts/verify_random_domains.py`：limit/range/分组/hybrid/query 聚合/faceted 全部域检查 + 分布打印 |
| 探针 | 21 个 `probe_milvus_*.py` + 2 个 `repro_*.py`，只读（`probe_milvus_analyzer_schema.py` 是唯一的写探针，建临时集合后自清理）；只作为实测证据，不参与 fuzz 主循环 |
| 历史假不变量 | 旧 oracle 时代撤回过 **9 次**假不变量；规则/守卫文档中保留这些教训 |

---

## 3. 实测事实库

### 3.1 通用

| 事实 | 值 / 行为 |
| --- | --- |
| top-k 域 | `[1, 16384]`；`0`/`-1`/`16385` → 1100 `topk [...] is invalid` |
| `offset` 窗口 | `offset + limit ≤ 16384`（search 与 query 都是） |
| `limit=0` | search 拒绝；query 表示“全部行”（需非空谓词） |
| 分值字段 | `distance`；相似度度量 `{IP, COSINE}` 降序，其余升序 |
| 常用错误码 | 1100 参数/计划、1700 字段不存在、1801 JSON 类型、1802 缺参、1805 hybrid 空结果序列化、2028 函数不存在、2042 segcore 搜索期失败 |
| 转义 | 仅 `\" \\ \b \f \n \r \t` 与 `\uXXXX`；`\/`、`\0`、尾部裸 `\` 被拒 |

**Entity 端点全集（REST v2，源码 `handler_v2.go`）**：`search`、`query`、`get`、`delete`、
`insert`、`upsert`、`advanced_search`、`hybrid_search`。**没有** `search/iterator`、
`search/aggregation`、`search_by_ids` 路由；聚合与主键检索都是 `search` 的 body 字段。
`advanced_search` 与 `hybrid_search` 共用同一 handler。

### 3.2 Grouping search（`search`）

| 项 | 实测 |
| --- | --- |
| 字段名 | 只有 `groupingField`；`groupByField`/`group_by_field` **静默忽略** |
| `groupSize` | 1..10（服务端配置上界）；0/-1/11 → 1100 |
| `limit` / `offset` | 计组 / 跳组 |
| strict | 每组恰好 `group_size` 行（组不足除外），总行数 = `limit × group_size`，nq 块边界可推导 |
| 非 strict | 填充规则不透明（已标“不追”），框架以 strict 为主 |
| `orderByFields` | 组间按组内头名实体排序；组内仍按分数降序 |
| 组合 | range + grouping → 1100；filter/consistency 可组合。query 端点带 grouping 字段 → 静默忽略 |

### 3.3 Hybrid（`hybrid_search`）

| 项 | 实测 |
| --- | --- |
| 子请求 | 1..50+ 接受；所有子请求 nq 必须相同；子 limit `[1,16384]` |
| data | dense 场收向量；BM25 函数场只收**字符串**（数字 → 1801）；裸 sparse dict 在函数场被拒 |
| rerank | 必填；rrf `k∈[1,16383]`（缺省 60），weighted 权重逐项 `[0,1]` |
| 分数 | `rrf = Σ1/(k+rank_i)`、`weighted = Σw_i·s_i`，响应 `distance` 即重排分数，逐行可复算 |
| 顶层 limit | 可选；缺省 = 子 limit 之和（并集去重）；`0` → 1100；大于并集静默封顶 |
| 顶层 orderByFields | **REST 未解析**（`HybridSearchReq` 无该字段）→ 无可见效果 |
| 顶层 groupingField | 被接受；语义未验证（需组值重复的数据集） |
| `advanced_search` | 与 `hybrid_search` 同一 handler（免费等价检查） |

### 3.4 Query 聚合（`query`）

| 项 | 实测 |
| --- | --- |
| 函数 | `count(*)`、`count(field)`、`sum`/`avg`/`min`/`max`（数值）；`median` 不支持；`sum(varchar)` → 1100 |
| 投影 | 有 `groupByFields` 时 `outputFields` 只能 = 分组键 + 聚合表达式；其他字段 → 1100 |
| 分页 | `limit` 计组、`offset` 跳组、`limit=0` = 全部组；`orderByFields` 需正 limit；`count(*)`+其他聚合不可分页 |
| 排序 | 不能按聚合别名排序 |
| 空集 | `count(*)`=0、`sum/min/max`=null、**`avg` → 1100 division by zero**（§3.7） |

### 3.5 `exprParams` 模板（`search` 与 `query` 都支持）

| 项 | 实测 |
| --- | --- |
| 语法 | `{p0}`、`{ p0 }` 合法；`{}`、`{p-0}`、`{p.0}`、`{0p}`、`{{p0}}` → 解析错误 |
| 位置 | 比较右值、`in`/`not in` 列表、`like` 模式；不能放字段名、不能放 `is null` |
| 类型 | int/float/bool/string/同构数组；空数组、null、object、嵌套/混合数组 → 1100 |
| 语义 | 按类型绑定，不做表达式解析（引号/反斜杠/换行都是数据）；int64 精确 |
| 错误 | 缺参 → 1100；多余未引用参数忽略；同名占位符可重复 |
| 等价性 | 与字面量版逐行相同（search 比 id 序列、query 比行多重集） |

### 3.6 Faceted search（`searchAggregation`）

| 项 | 实测 |
| --- | --- |
| 响应 | `data` = 每 query 一块 `{buckets:[...]}`；顶层 `aggTopks`（`len==nq`、和=桶数）；**没有行** |
| 桶 | `{key:[{fieldName,fieldId,value}], count, metrics, hits, subGroups}` |
| `count` | **窗口内计数** = `min(真实组基数, topHits.size)`；无 `topHits` 时每桶只聚合 1 个且不返回 hits |
| 覆盖 | `topHits.size ≥ 最大组基数` 时 `sum(count) == count(*)`；实测 1200 |
| metrics | `avg/sum/min/max/count`（大小写不敏感）；`median/stddev/count(*)` → 1100；`sum/avg` 对 varchar → 1100，`min/max` 可 |
| order | 只有保留键 `_key` 或 metric 别名；`count`/字段名 → 1100 |
| topHits.sort | 多键为**字典序**；字段必须存在、方向合法 |
| nq | 每 query 一块，相同 query 向量两块完全相同 |
| 空结果 | `data=[{"buckets":[]}]`、`aggTopks=[0]`（形状保留） |
| **entry 预算** | 单层 `nq×size×topHits ≤ 10000`；有 sub 时本层再乘 `sub.size`；子层 `nq×size×sub.size×sub.topHits ≤ 10000`；`searchSize ≤ 10000` |
| 互斥 | `offset`、`groupingField/groupSize/strictGroupSize`、`orderByFields`、`ids` 全部 1100；hybrid 侧直接拒绝 |

### 3.7 已知服务端行为 / 缺陷（含当前裁决）

| # | 现象 | 证据 | 裁决 / 状态 |
| --- | --- | --- | --- |
| 1 | **空结果集上的 `avg()` → 1100 division by zero**；同一谓词下 `count`=0、`sum/min/max`=null | 早期 P0-1 记录（`CONVERSATION_HANDOFF.md` §8.5）；2026-10-26 的 10000 条全量跑 9/10000 命中（全部 `count(*)+avg(...)`、`limit=0`、谓词恒空） | **已归因（2026-10-27）**：`engine.expected_rejection` 新增 `empty_result_avg_division_by_zero`（`kind=QUERY` + `limit=0` + 聚合含 `avg(` + 1100 + `division by zero`）；10k 归档 9/9 重分类为 expected，不再计入 `failed`。框架保持现状。**不提交 issue（用户决定）**：同一根因由 [#53204](https://github.com/milvus-io/milvus/issues/53204) 跟踪，修复 PR [#53206](https://github.com/milvus-io/milvus/pull/53206) 仍 open（2026-10-27 22:07 未合并）；等合并后用新构建复测零行 `avg`。草稿保留在 `output/issue_avg_empty_division_by_zero.md` |
| 2 | **空 hybrid 结果 → 1805**（无法序列化） | `output/issue_hybrid_1805.md`、`m1_bisect_1805.txt` | 已作为 Milvus 缺陷提 issue（回复在 `issue_hybrid_1805_reply.md`）；生成端默认继续打 |
| 3 | **filtered range 检索返回低于 radius 的行**（`radius` only + filter + 较大 limit） | `output/issue_range_radius.md`、`scene_capture_selfcompiled.md`、`repro_milvus_range_radius.py`；2026-10-28 的 mixed-10000 又命中 26 条（含 `-20683`、`-587677`、`-454491` 量级分数）；2026-11-01 fresh 复现：create+load 0 条，release+load 无 flush 0 条，flush only 0 条，**flush + release/load 8 条低于 radius=0（first `-0.005113402`）**，加 `range_filter=3e38` 后 0 条（`output/filtered_range_restart_repro.txt`）；**2026-11-02 维护者在 `3.0-20261101-9f875997` 独立复现**（8 查询违规数 `[10,5,9,9,15,2,7,22]`，sealed HNSW_SQ/SQ4U/refine/FP16，FLAT 干净） | **已提交并进入 triage（2026-11-02）**：维护者复现并 assign 给另一位维护者；定位到 sealed HNSW_SQ 的 filtered radius-only 路径，但“refine 后缺最终 radius 检查”仍未在代码中验证。本地 issue 已记录该状态；等 fix/nightly 后再验证 |
| 4 | BM25 反向 range → **2042** 而非 1100 | §3.9（`range` 行） | 校验不干净；生成端不默认画反向对 |
| 5 | `type:"chinese"` analyzer 建表成功但**静默 0 行**（`tokenizer:"jieba"` 正常） | P2 探针 | 已知静默陷阱；FTS 族用 english/jieba，不把 chinese 当生成目标 |
| 6 | `type:"Text"/LOB` 需 StorageV3，当前实例 1100 | P2 探针 | 不可用 |
| 7 | `searchSize` 语义未明（对计数无影响） | faceted 探针 | 生成端恒发 0；留作差分 oracle |
| 8 | hybrid 顶层 `orderByFields` 被静默忽略 | M1 探针 + 源码 | 已知；不做正向测试 |
| 9 | **建表 `analyzer` 键被静默忽略**（describe 可见，字段仍用默认 analyzer） | `output/m2_analyzer_schema_probe.txt` | 已确认；必须用 `analyzer_params`；`milvus_setup` 与 `milvus_config_fts.json` 已固定 |
| 10 | `PHRASE_MATCH` 浮点 slop `1.5` 被接受但等同 0 | `output/m2_text_match_probe.txt` | 生成端只画整数 slop；浮点只作为 invalid 形态 |
| 11 | **`query` 端点接受 `limit=-1`**：返回全部 1200 行；带 `offset` 时 offset 被忽略 | `output/negative-300` 的 8 个 `topk_negative` acceptance；直接复现 `limit=-1, offset=5` 返回 id 0 起 | **已确认是 REST 映射缺陷（2026-10-28）**：`handler_v2.go` 只在 `Limit > 0` 时转发 `LimitKey`，负值被当成“未提供”；proxy `task_query.go` 默认 `Unlimited=-1` 且只在 limit 存在时解析 offset；#19482 的修复提交 `d0b756c` 已明确把负 limit 判为非法，但 REST 绕过了它。草稿 `output/issue_rest_query_negative_limit.md`；未提交 |
| 12 | **filtered dense search + 反向 range pair 返回 code 0（空集）**，不是 2042 | `output/negative-300` 的 6 个 `range_reversed` acceptance；§3.7-#3 同一过滤/range 家族 | **已知家族**：与 #3 的 filtered-range 缺陷同源；负向探针保留，作为该缺陷的回归信号 |
| 13 | `doc_id in []` 在 query/search 都返回 code 0、0 行 | `output/negative-100` 的 6 个 acceptance（已从负向 case 移除） | 视为合法 SQL 语义（空集合谓词恒假），不作为 bug |

### 3.8 未探明 / 待确认

- hybrid + `groupingField` 的分组语义（需组值重复的混合集合）
- `query` 端点 `limit=0` + `offset>0` 的语义（本次只测了 `limit=-1` 忽略 offset；`limit=0` 是否也应解析 offset 待确认）
- filtered-range 的通用性：**已修正**——fresh collection 在 `flush + release/load` 后稳定复发
  （§3.7-#3、`output/filtered_range_restart_repro.txt`）；之前“fresh 不复发”是 growing segment
  的假阴性。仍需补不同 index type 的 flush/reload 矩阵
- REST v2 应用错误仍统一返回 HTTP 200（#50353 open，只有一条 2026-06-08 评论称这是 API 级设计，
  建议文档说明客户端检查 body `code`；无修复 PR，milestone 从 2.6.19 一路挪到 2.6.25 仍未关闭）。
  v3.0.3 search 对 `limit=-1` 的实际响应是 HTTP 200 / `code 1100`，不是接受该参数。
- hybrid 子请求数上限（≥50）
- 非 strict 分组的填充规则
- `rank_group_scorer` 语义
- `analyzerNames` 的实际作用（当前实测为静默忽略，可能只在多 analyzer 字段上有意义）
- `TEXT_MATCH` 挂在 `search` 载体上的行为（本次只在 `query` 端点实测；`search` 只测了 FTS + filter）
- `type:"chinese"` 作为**字段 analyzer** 时是否仍静默 0 行（本次只测了 `run_analyzer` 的 `analyzerParams`）
- `PHRASE_MATCH` 的 stopword 位置压缩细节（english 下停用词被移除，位置是否压缩未逐例复核）
- `searchSize` 对候选集的影响
- `_key` 多字段排序的确切比较方式（当前按 tuple 比较，遇反例先沉默）
- 裸 sparse 场 / binary / fp16 / int8 的 REST data 表示（只在函数场上测过文本）

### 3.9 文本检索面（FTS / TEXT_MATCH / analyzer）——已探明，尚未接入

> 2026-10-27 已补正式 probe（证据在 `output/`）：`probe_milvus_analyzer.py`、
> `probe_milvus_analyzer_schema.py`（写探针，建临时集合）、`probe_milvus_fts.py`、
> `probe_milvus_text_match.py`、`probe_milvus_text_profile.py`。结论先行：
>
> - 现有 `vdbfuzz_1026` / `vdbfuzz_m1_full` 的 `text` 是 **standard**（不词干、保留停用词）；
>   要用 english 必须显式 `analyzer_params`（§3.10），或新集合的 `text_en`（§3.11）。
> - `TEXT_MATCH` 需要 `enable_match`，两个现有集合都没有 → 只有 `vdbfuzz_p2_fts` 能打。
> - FTS 不需要 `enable_match`，现有集合就能打；`vdbfuzz_p2_fts` 两个稀疏场都可打。
> - 文本画像（`run_analyzer` token → ids）对抽样 token 与 TEXT_MATCH / FTS 集合**完全相等**，
>   因此 M3/M4 可以用精确集合/df/位置 oracle，而不是只靠“干净词子集”。

**A. 独立 FTS 走的是同一个 `search` 端点**

```json
{"collectionName":"vdbfuzz_m1_full","data":["wireless headphones"],
 "annsField":"text_sparse","limit":3,"outputFields":["text"],
 "searchParams":{"metric_type":"BM25","params":{}}}
```

| 项 | 实测 |
| --- | --- |
| `data` | 字符串列表；裸字符串 → 1801；空列表 → 1802；`[""]` → code 0、0 行 |
| `annsField` | 必须是 BM25 函数**输出**的稀疏场；指向 VarChar 源字段 → 1801；指向 dense 场 → 1801 |
| metric | `"BM25"` 或省略（等价）；`"IP"` → 1100 `must use BM25`；小写 `bm25` → 1100（大小写敏感） |
| 分数 | `distance` 是 BM25，越大越相关，块内降序；多词是 **OR/并集**；两词文档分数 = 单词分数之和（实测最大误差 1.0e-7） |
| 重复性 | 同请求多次结果逐行完全一致；同分样例按 id 升序（只作观察，不作断言） |
| nq>1 | `data` 多字符串 = 多 query，响应为连续块，`topks` 给块大小；每块与单独请求逐行相同；重复文本不去重 |
| limit/offset | `[1,16384]`；`offset+limit ≤ 16384`；`limit=0`、`16385` → 1100 |
| range | `radius` 是**严格下界**（score > radius），`range_filter` 是**闭上限**；只给 radius 合法，只给 range_filter → 1100 `range_filter requires radius`；反向对/相等 → **2042** |
| 空结果 | 无匹配词/空串 → code 0、0 行（没有 1805 问题） |
| 完整性 | 单词 `wireless` 的 LIKE 计数 = 81；`limit=16384` 返回的 81 个 id 与 LIKE 集合完全相等；`text_en` 的 `fox`/`foxes` 都 103（english 词干），`the` 0（停用词） |
| 未知参数 | `searchParams.params` 里的 `k1`/`b`/`nonsense` 静默忽略 |
| 多文本场 | `vdbfuzz_p2_fts` 一个集合两个 text→sparse 函数均可打；standard 与 english 的匹配集按 analyzer 分离 |

**B. `TEXT_MATCH` / `PHRASE_MATCH`（可独立于 FTS 交付）**

- 前置：字段必须同时 `enable_analyzer:true` 和 `enable_match:true`（缺 `enable_match` →
  1100 `field ... does not enable match`；缺 `enable_analyzer` → 建表即 1100）；**不需要 BM25 函数**
- 大小写：函数名与查询词都不敏感（`text_match` 可用；`TEXT_MATCH(text,"WIRELESS")` 与 `"wireless"` 同集）
- 多词是 **OR**；token 级匹配（`wire` 不命中 `wireless`，overlap 仅 1 条 `wire-less`）；
  标点被剥离（`wire-less` ≡ `wire`）；空查询串 → 0 行
- 停用词 / 词干取决于字段 analyzer：standard 下 `the` 73 行、`fox`≠`foxes`；
  english 下 `the` 0 行、`fox`==`foxes`（103）、`run`==`running`（117）、`wire`==`wired`（144）
- 非字符串字段 → 1100；字段不存在 → 1100；拼错/未知函数（`TEXTMATCH`/`MATCH`）→ **2028**；
  参数个数不对 → 1100
- `PHRASE_MATCH(field,"a b",slop)`：slop 0 相邻；1 允许 1 个间隔词；2 允许 2 个间隔词/相邻逆序；
  缺省 0；负 slop → 1100；浮点 `1.5` 被接受但行为等同 0（`camera number` 0 行）；空短语 → 0 行
- 否定：`not TEXT_MATCH(...)` 与 `!(TEXT_MATCH(...))` 都合法，集合是精确补集（1200−51=1149）
- 可与标量谓词、FTS 组合（`TEXT_MATCH(...) && price >= 500` 实测 6 行；
  同一过滤下 FTS 与 TEXT_MATCH 集合相等）
- 查询窗口：`limit=0` 在非空谓词下 = 全部（51 行）；`limit=16385` → 1100 `invalid max query result window`；
  `offset+limit ≤ 16384`，offset 窗口与无 offset 结果切片一致

**C. analyzer 矩阵**

| 配置 | 行为 |
| --- | --- |
| `{"type":"standard"}` | 小写、保留停用词、不词干；中文整段可能被当作一个 token |
| `{"type":"english"}` | 小写 + 停用词 + 词干（`foxes`→`fox`、`running`→`run`、`the` 移除） |
| `{"type":"chinese"}` | `run_analyzer` 可返回分词（含重叠 token）；旧 P2 探针的“建表成功但静默 0 行”尚未复测，仍不当作生成目标 |
| `{"tokenizer":"jieba"}` | 中文正常；英文文本会产出空格 token（§3.10 schema probe） |
| 非法 analyzer | `run_analyzer` 传非法 type → **2001**；非法 JSON → **2024**；建表期非法 analyzer 仍按旧观察为 1100 |
| schema 键 | **`analyzer_params` 才生效**；`analyzer` 被 create 接受、describe 可见，但字段仍用默认 analyzer（§3.10） |

**D. 稀疏索引与建表**

- `indexType:"SPARSE_INVERTED_INDEX"`，`metricType:"BM25"`
- `params.inverted_index_algo ∈ {TAAT_NAIVE, DAAT_WAND, DAAT_MAXSCORE, BLOCK_MAX_MAXSCORE,
  BLOCK_MAX_WAND, SINDI}`（`SINDI` 是 algo 值，不是 indexType）
- 一个 collection 可有多个 text→sparse 函数（`vdbfuzz_p2_fts` 实测 2 个）；**建表非原子**
  （索引参数非法时 collection 会残留，prepare 脚本要先 `collections/has` 后清理，失败重试一次）
- `dataType:"Text"` → 1100（需 StorageV3）

### 3.10 `run_analyzer`（`/common/run_analyzer`，2026-10-27 实测）

> 证据：`output/m2_analyzer_probe.txt`（只读）、`output/m2_analyzer_schema_probe.txt`
> （写探针：建 5 个 `tmp_analyzer_*` 集合后全部 drop）。

| 项 | 实测 |
| --- | --- |
| 端点 | `POST /v2/vectordb/common/run_analyzer` |
| 请求 | `text[]` 必填；`fieldName`、`analyzerParams`（**字符串里的 JSON**）、`withDetail`、`withHash`、`analyzerNames` |
| 响应 | `data.results[].tokens[]`；`withDetail` 才有 `startOffset/endOffset/position/positionLength`；`withHash` 才有 `hash` |
| 文本对齐 | `results[i]` 对应 `text[i]`；重复文本结果相同；同一请求重复结果逐 token 相同 |
| `fieldName` | 用字段自己的 analyzer（`text`=standard → `foxes/running/the`；`text_en`=english → `fox/run`） |
| `analyzerParams` | 覆盖字段 analyzer；`{"type":"standard"}` 与 `text` 相同；`{"type":"english"}` 词干/去停用词；`{"type":"chinese"}`、`{"tokenizer":"jieba"}` 可用 |
| 冲突 | 同时给 `fieldName` 和 `analyzerParams` → **1100** |
| `analyzerNames` | 给 `["english"]`、`["standard"]`、`["nope"]` 都返回字段默认 token → **静默忽略** |
| 空/缺参 | `[""]` → code 0、1 个空 token 列表；`text: []` → code 0、`results: []`；缺 `text` → 1802；`text` 非列表/含非字符串 → 1801 |
| 错误 | 未知字段 → 1700；未知 collection → 100；非法 analyzer type → **2001**；非法 JSON → **2024**；`analyzerParams` 传对象而非字符串 → 1801 |
| offset | **字节偏移**，不是字符：中文 token `无线` 的 span=6、字符数=2、UTF-8 字节数=6 |
| hash | 无符号 32 位量级（实测 9–10 位十进制），同一 token 稳定；`withHash` 不改变 token 序列 |
| 长度 | 512 上限字段上送 1000 字符仍 code 0（按输入全部分析，不报超长） |
| 无提示 | 不给 collection/field/params → 默认 standard 行为（`foxes/running/the`） |
| **schema 键** | 建表 `elementTypeParams` 用 **`analyzer_params`** 才生效；`analyzer` 被接受、describe 可见，但字段仍是默认 analyzer（写探针 5 变体：2 个 `analyzer` 变体全部不词干，2 个 `analyzer_params` 变体全部词干，jieba 变体分词正常） |

### 3.11 `vdbfuzz_p2_fts`（TEXT_MATCH 专用集合，2026-10-27 建立）

> 建立脚本：`scripts/prepare_fts_collection.py --reset`（配置 `milvus_config_fts.json`）；
> 证据：`output/m2_fts_prepare.txt`、`output/m2_text_profile_probe.txt`。
> **不要**用 `python -m vdbquerygen --prepare --config milvus_config_fts.json` 重灌：
> 通用 preparer 会用模板化文本 upsert，覆盖这批为探针设计的语料（schema 相同，不会报错）。

| 项 | 值 |
| --- | --- |
| 行数 | 1200（确定性，seed 17） |
| schema | `id` Int64 PK；`embedding` FloatVector 128 COSINE；`image_dense` 32 IP；`text` VarChar(512) standard + `enable_match` → `text_sparse` BM25；`text_en` VarChar(512) english + `enable_match` → `text_en_sparse` BM25；`doc_id`/`price`/`category` |
| 函数/索引 | 2 个 BM25 text→sparse 函数；4 个索引（2 dense AUTOINDEX + 2 `SPARSE_INVERTED_INDEX`/BM25） |
| 语料 | 14 名词 + 14 形容词 + 10 词干对 + 停用词 + 标点/引号/反斜杠 + 每 40 行一段中文；每行都有 `product number <id>`（两个 df=1200 的 token） |
| 画像规模 | `text`：1261 tokens / 6885 postings；`text_en`：1249 tokens / 6765 postings |
| 精确闭环 | 抽样 24 个 token，`run_analyzer` 索引集合 == `TEXT_MATCH` 集合 == FTS 集合（两字段全部 `equal=True`） |
| 停用词 | english 的 `the/of/and/to` 不在索引里，TEXT_MATCH 返回 0；standard 的 `the` 有 73 行 |
| 词干对照 | `fox`/`foxes`：standard 54/49，english 都 103；`run`/`running`：53/64 vs 117/117；`the`：73/0 |
| 中文 | 整段被当作 1 个 token（standard 与 english 都观察到），TEXT_MATCH/FTS 与画像一致 |

> **2026-10-28 复测（10:15 目标恢复）**：`vdbfuzz_1026` 的 `text` 画像为 **1200 docs / 1235 tokens /
> 7538 postings**；`wireless` 81、`camera` 108、`the` 0（语料里没有 the）。`MilvusProfiler.text_profiles()`
> 批量 `run_analyzer` 正常，FTS 实跑的前置条件已满足。

---

## 4. 后续扩展与改进方向

> 排序依据：**新打开的服务端代码路径 × oracle 可判定性 × 已知 bug 密度 × 与现有族的组合乘数**，
> 不是工期。状态：`候选` / `进行中` / `已完成` / `暂缓`。
> 文本面三项（FTS → TEXT_MATCH → run_analyzer）共享同一套“干净 token”判定，可以连续做；
> 若想先要最低成本的产出，`run_analyzer` 也可以单独提前。
> **执行序列见 §4.6**：候选不变，那里给出 M0–M6 的先后、逐步改动与验收门禁。
> **未来扩展路线见 [ROADMAP.md](ROADMAP.md)（2026-11-01）**；本文保留已实现能力、实测事实和执行计划，路线图单独维护。

### 4.1 新族（按性价比）

| # | 方向 | 形态 | 打开的新面 | 主要 oracle | 前置 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **FTS / BM25** | KIND | 稀疏索引全链路（SINDI/Block-Max WAND/MaxScore）、BM25 打分、analyzer | containment / df 计数 / 集合相等 / 分数可加 / range（五层，见 §4.1.1） | 探针已固化（§3.9）；现有 `vdbfuzz_1026` 即可，无需新集合 | **已完成核心（M3，2026-10-28）**：300/2000 条 0 失败 0 违规；score-additive/prefix/hybrid-unlock 可选 |
| 2 | **TEXT_MATCH / PHRASE_MATCH** | GRAMMAR | 文本谓词、slop 位置语义、停用词/词干；挂到全部 5 个载体上 | 精确 token 包含 / OR 等价 / slop 必要条件 | `vdbfuzz_p2_fts` 已就绪（§3.11） | 候选（M4，下一步） |
| 3 | **run_analyzer** | KIND | 新端点；`analyzerParams` 是**字符串里的 JSON**（双层解码） | token 序列/offset/hash；入参形态等价；withDetail 开关不变性 | 事实已固化（§3.10）；不需灌数 | **已完成（M2，2026-10-27）** |
| 4 | **StructArray 谓词** | GRAMMAR+DATA | `element_filter`、MATCH_ANY/ALL/LEAST/MOST/EXACT、`tags[0].name`、`array_length()` | 客户端嵌套逐行判定 | StructArray 集合 | 候选 |
| 5 | **membership_match / roaring_match** | GRAMMAR | 3.0 新过滤节点（Bloom/Roaring） | 与 `in` 的集合等价 / 空集 / 类型拒绝 | 探针 blob 形态 | 候选 |
| 6 | **JSON / Array 谓词** | GRAMMAR+DATA | `json_contains(_all/_any)`、`array_contains`、`array_length`、JSON 路径 | 客户端对画像值重算 | JSON/Array 字段 | 候选 |
| 7 | **StructArray 元素检索** | KIND | 元素级向量检索 + max/sum/avg/top-k collapse + 元素级 range/group-by | 子分数 collapse 重算（中强） | 复用 #4 的 schema | 候选 |
| 8 | **binary / raw sparse / fp16 / int8** | DATA | 四条 `convertQueries2Placeholder` 分支 + 拼写校验 | 对抗值矩阵 / 距离序 / 稀疏算法互换等价 | 新集合 + 模型 `SparseVector`/bytes | 候选 |
| 9 | **functionScore / functionChains** | KIND/AXIS | `$score` 改写、stage/op | 先只做拒绝矩阵 | 公式未探明 | 候选 |
| 10 | **get / ids 跨端点恒等** | KIND | 主键路径 | `get` == `query id in` == `search ids` | 已回退过一次（oracle 弱） | 暂缓 |

#### 4.1.1 FTS / 文本匹配的实现前提（从旧 P2 计划继承）

- **2026-10-27 更新**：`run_analyzer` + 文本画像已经证明 `token → ids` 能**精确预测** TEXT_MATCH
  与 FTS 集合（§3.11，两字段 24/24 全等）。所以优先用精确 token 集合 / df / 位置；
  只有画像不完整、或 analyzer 与索引不一致时，才退回下面的“干净 token”子集判定。
- **干净 token（clean token，兜底方案）**：english analyzer 会做停用词 + 词干，所以“行里含查询词”≠
  “行命中该词”。流程：对候选词逐个验证 `TEXT_MATCH(word)` 的 id 集 == 字面包含 `word` 的 id 集，
  通过者进 `FTS_TOKENS`；生成端只从干净池取词，oracle 只对干净 token 断言，其余沉默。
- **五层 oracle**：行级 containment → 数量 `len == min(limit, df)` → 集合相等（`limit ≥ df`）→
  分数降序 → 窗口（`limit-1` 前缀、`offset` 窗口）。完整语料（画像覆盖全表）时后四层才开。
- **落地进度**：`probe_milvus_fts.py` ✅、`vdbfuzz_p2_fts` ✅（双 analyzer + enable_match + BM25）、
  `probe_milvus_text_match.py` ✅、画像闭环 ✅；`QueryKind.FTS` + `text_field` ✅、
  `MilvusProfiler.text_profiles()` ✅、`--fts-rate` + 独立 RNG ✅、containment/count/set + offset 窗口 ✅、
  **300/2000 条实跑 0 失败 0 违规 ✅**；**剩余可选**：`fts_score_additive`、prefix 窗口、
  hybrid 文本子请求 `hybrid_score_exact` 解锁，然后进入 M4 的 `TextMatch`/`PhraseMatch` 节点。
- **不要做**：把 `type:"chinese"` 当生成目标（静默 0 行）；反向 range 对（2042，校验不干净）。

### 4.2 轴与组合（低成本，提升组合覆盖）

| 方向 | 说明 | 状态 |
| --- | --- | --- |
| `consistencyLevel` 5 值 | 等价 oracle（各 level 结果一致）；源码枚举已在 `utils.go` | 候选 |
| `partitionNames` | 需先建分区；集合约束 oracle 强 | 候选 |
| header 轴 | `Accept-Type-Allow-Int64`（id 类型往返）、`DB-Name`、`Request-Timeout` | 候选 |
| search `orderByFields` | 与 score 序的关系（top-k 前/后）需探针；hybrid 不支持 | 候选 |
| 拼写等价 / 歧义拒绝 | `group_by_field` vs `groupingField`、`order_by_fields` vs `orderByFields`、`params` 嵌套 vs flat、`ignoreGrowing` 别名 | 候选 |
| `advanced_search` ≡ `hybrid_search` | 零适配器改动的等价检查 | 候选 |
| 参数敏感性差分 | 同 query 换一个（应被忽略的）searchParams → 结果必须相同 | 候选 |
| 值保真矩阵 | int64 > 2^53、±2^63、JSON number、bytes 在 ids/exprParams/searchParams/聚合 | 候选 |
| range 单边/边界 | 只有 `radius`、只有 `range_filter`、等值、±1e30 | 候选 |
| distance 度量（L2 等） | `RangeSearchSpec` 的反向序分支至今未被执行 | 候选 |
| 组合拒绝矩阵 | 新特性 × 新特性/旧轴：只允许受控错误码（1100/1801/1802），出现 500/2042/部分成功即信号 | 候选 |

### 4.3 工程改进

| 方向 | 说明 | 状态 |
| --- | --- | --- |
| `expected_rejection` 归因 | 把“空集 `avg`”等已知服务端行为归因，让 `failed` 只统计真问题 | **已完成（2026-10-27）**：空集 `avg` + 无界扫描两类；10k 归档 9/9 重分类 |
| 固定混合 / `--no-scheduling` | 关闭维度衰减，保证长跑的族占比符合配置 | **已完成（2026-10-27）**：`--no-scheduling` / runconfig `scheduling:false`；300 条纯 analyzer 验证 |
| 负向 / 非法输入 fuzzing | 对合法 seed 做单点非法变异，按 `expected_codes` 判定：预期拒绝不算失败，意外接受/500/2042 才计 bug | **已完成（2026-10-28）**：`--negative-rate`、12 个 case、`bug_class`；300 条实跑 286 expected + 14 acceptance 候选 |
| 选择性带 / 空结果矩阵 | 用画像计数把 filter 压到 0 行 / 1 行 / 10% / 50% / 100%，命中 pushdown、range、聚合边界 | **已完成（2026-10-28）**：`--selectivity-rate`、5 个带；300 条实跑 2 个 `range_bounds`，均复现已知 filtered-range 家族；`zero` 带即空结果 |
| 跨端点差分 | 同一 filter 的 filtered search 结果必须是 scalar query 结果集的子集 | **已完成（2026-10-28）**：`search_query_subset`；300 条 oracle_rate=1 实跑 0 违规 |
| 已知修复 issue 隔离 | 已提 issue 且上游已修复的演示单独计数，不污染 `failed`；可切回严格模式验证修复 | **已完成（2026-10-31）**：`known_issue_counts`；hybrid 1805 + query `limit=-1`；1000 条 mixed `failed` 11→4（只剩 filtered-range），`--report-known-issues` 可复原 |
| 状态写后读最小闭环 | 写后可见性、delete/upsert、flush/release/load、count/query/search 一致性 | **已完成（2026-11-02，最小版 + 并发/consistency）**：`statefuzz.py`、`scripts/state_fuzz.py`、`vdbfuzz_state`；字段/冲突/stats、insert+mixed `--readers`、compact、partition probe；全部 0 mismatch |
| 数据分布/schema 矩阵 | empty / one / ties / nulls / all_null / skewed / high_card / multi_segment / JSON+Array | **第一版完成（2026-11-02/04）**：config 驱动；all_null/skewed 专打 NULL 聚合与超大 hot group；JSON/Array 10 谓词；`coverage_counts` + 4 个 family focus config |
| 表达式语义等价差分 | 同语义、不同 filter 语法必须选同一 id 集 | **已完成（2026-11-04）**：double-negation / swap / De Morgan / IN 重写；`--expr-equiv-rate`；`filter_equivalence` |
| literal / value chaos | 引号、转义、Unicode、边界、长串和非法字面量矩阵 | **已完成（2026-11-05）**：`--literal-chaos-rate` + `scripts/literal_rejection_probe.py`；500 条 0 failed，拒绝矩阵 9/9 |
| 搜索侧数据扰动 | vector 内容 / nq / search params 组合 | **已完成（2026-11-05）**：`--search-chaos-rate`；500 条 search-chaos，0 failed |
| search-param 矩阵 | ef/refine/range/类型/未知参数 | **已完成（2026-11-05）**：18 个 case 18/18；`ef="64"` 1 个 suspicious |
| 多 seed 批跑 + 汇总 | 一个入口跑 N 个 seed，汇总 `index.md` | 候选（旁路，不挡新族） |
| 精确 oracle 增强 | 拉向量到客户端（query 端点投影向量场）做 range / faceted 完整性重算 | 候选（需探针） |
| faceted 深化 | `searchSize` 差分、`_key` 多字段排序、topHits 排序与 `_key` 交互 | 候选 |
| 失败自动最小化 | 现有 outcome 已含完整请求；可加“删叶子/降 limit”的最小化器 | 候选 |
| 覆盖率对接 | `--coverage-file` 已接外部 JSONL；需要服务端插桩（gRPC 侧或 build 插桩） | 候选 |

### 4.4 数据 / 部署扩展

| 方向 | 说明 | 状态 |
| --- | --- | --- |
| 新 schema 集合 | nullable / JSON / Array / StructArray / binary / sparse / float16 / int8 / L2 metric | 候选（多个族的前置） |
| 版本矩阵 | 目前只声明 3.0.1/3.0.3 的实测；换版本必须重跑全部 probe | 约定 |
| 多目标实例 | 现在单实例单集合；可做多 target 并行 | 候选 |

### 4.5 明确不做

| 项 | 原因 |
| --- | --- |
| search / query **iterator** | REST 无路由（只有 gRPC/SDK） |
| `Text` / LOB | 当前实例需 StorageV3（`useLoonFFI`） |
| external collection / snapshot / import | 部署与数据依赖重，oracle 弱 |
| RLS | 需策略环境；收益只有接受性 |
| `advanced_search` 单独作为族 | 同一 handler，只做等价检查 |
| consistency / partitions **单独**打 | 只作为组合轴 |
| functionChains 全语义 | 没有公式 oracle 前只做拒绝矩阵 |

### 4.6 分阶段执行计划（2026-10-27 在线修订版）

> §4.1–§4.4 是候选池；本节只回答**执行顺序**：先做什么、每步改哪里、怎么验收、
> 什么条件才允许进下一步。两条硬规则贯穿全程：
>
> 1. **probe 先行**：没有 `output/*_probe*.txt` 支撑的语义不写进 oracle（§1 契约 3）；
> 2. **流不变**：新族/新轴在 `rate=0` 时零 RNG 消耗，`verify_stream_stability.py` 必须始终
>    90/90 + 90/90，`verify_random_domains.py` 全过。
>
> **环境状态（2026-10-28 10:15 更新）**
> - 目标 `172.29.7.236:19530` **已恢复**（`collections/list` 正常）；文本画像预检通过
>   （`vdbfuzz_1026`：1200 docs / 1235 tokens / 7538 postings），FTS 可以实跑。
> - 已有集合：`vdbfuzz_demo`、`vdbfuzz_m1_grouping`、`vdbfuzz_m1_hybrid`、`vdbfuzz_m1_full`、
>   `vdbfuzz_1026`、`vdbfuzz_p2_fts`（M1 新建）。
> - 已完成：M0 空集 `avg` 归因；**M1 文本探针 + 新集合 + 画像闭环**；**M2 `run_analyzer` kind**
>   （300 条纯 analyzer 0 失败 0 违规）；**M3 FTS 核心**（300/2000 条 0 失败 0 违规）；
>   **负向探针 P0-1**（300 条：286 expected / 14 acceptance 候选）；
>   **选择性带 P0-2**（300 条：2 个 filtered-range 命中）；
>   **跨端点差分 P0-3**（300 条：0 违规）。
> - 预检结论已被正式 probe 取代：`run_analyzer`/FTS 可用；TEXT_MATCH 只在 `vdbfuzz_p2_fts` 可用；
>   schema 的 analyzer 键必须是 `analyzer_params`（§3.10）。
>
> **当前进度：M0 ✅ → M1 ✅ → M2 ✅ → M3 ✅（核心）→ M4 ✅（核心）→ M5 组合。**

#### 4.6.1 里程碑总览

| # | 主题 | 依赖 | 规模 | 出口条件（全部满足才算完成） |
| --- | --- | --- | --- | --- |
| **M0** | 空集 `avg` 归因（已完成）；check_target / 固定混合 / 多 seed（旁路） | — | 已完成 + 碎片 | 552 tests；10k 归档 9/9；旁路项不影响新族 |
| **M1** | ✅ 五个文本探针 + 新集合 `vdbfuzz_p2_fts` + 文本画像验证 | 服务器 | **已完成 2026-10-27** | 554 tests；事实入 §3.9/§3.10/§3.11；集合 1200 行；每字段 24 个 token 的预测集 == TEXT_MATCH == FTS |
| **M2** | ✅ `run_analyzer` kind | M1 | **已完成 2026-10-27** | 574 tests；300 条纯 analyzer 0 失败 0 违规；5 条新检查 + 3 个 companion 全过；`--no-scheduling` 加入 |
| **M3** | ✅ FTS / BM25 成为第七个 kind（现有 `vdbfuzz_1026` 即可） | M1、M2 | **已完成核心 2026-10-28** | 300/2000 条 0 失败 0 违规；containment/count/set/offset 窗口全开；score-additive/prefix/hybrid-unlock 为可选收尾 |
| **M4** | ✅ TEXT_MATCH / PHRASE_MATCH（`vdbfuzz_m4` fresh） | M1、M3 | **核心完成 2026-10-31** | 3 个载体；TEXT_MATCH 精确集合；PHRASE slop 0 精确；BM25↔TEXT_MATCH 等价；拒绝矩阵由 `m2_text_match_probe.txt` 覆盖 |
| **M5** | 组合与深化 | M3、M4 | 2 会话 | 组合矩阵只出现受控错误码；`advanced_search` 等价；单边 range / L2 分支 |
| **M6** | 数据模型面：StructArray → JSON/Array → membership → binary/sparse/fp16/int8 | M5 | 每项 2–4 会话 | 各自 probe + 集合 + oracle，逐项按 §6 checklist |

**排序取舍**
- **FTS 在 TEXT_MATCH 前**：FTS 在现有集合上就能打（不要求 `enable_match`），能最早产出第七个 kind；
  TEXT_MATCH 必须先建新集合。FTS 的 analyzer 管道与文本画像随后被 TEXT_MATCH 直接复用。
- **`run_analyzer` kind 在 FTS 前**：token 流是 FTS 五层 oracle 的输入；probe 在 M1 就做，
  kind 本身很小，先落地可以把“画像 → 预测集 → 校验”整条链跑通。
- **新集合在 M1 就建**：它是 TEXT_MATCH 的唯一前提，且建表/灌数/画像可一次完成，避免 M4 再等数据。
- 若只想要“最快可见的新 family”，可以跳过 M2，M1 后直接 M3；M2 后补。

#### 4.6.2 M0：已完成项与旁路项

**S0.1 空集 `avg` 归因（已完成 2026-10-27）**
- `engine.expected_rejection` 新增 `EXPECTED_REJECTION_EMPTY_AVG = "empty_result_avg_division_by_zero"`；
  规则：`kind=QUERY` + `limit=0` + 聚合含 `avg(` + `vdb_code=1100` + message 含 `division by zero`。
- 与无界扫描规则并列，**先判 avg**；两者都只归因，不改变其余优先级（transport / adapter / oracle 仍失败）。
- 证据：`tests/test_engine.py` +5 例（**552 tests OK**）；实跑空谓词 avg → 服务器 1100 division by zero →
  分类命中；`output/run/20261026T154221Z-random` 的 9 条归档失败 **9/9** 重分类。
- 文档：§2.7、§3.7-#1、§4.3 已更新。

**S0.2 旁路工程项（不挡主线，空档做）**
- `scripts/check_target.py`：连通性 / 集合 / 行数 JSON 预检（探针脚本自身也要内联超时与 fail-fast）。
- `--no-scheduling`：固定维度权重，长跑族占比符合配置。
- `scripts/run_seeds.py`：多 seed 批跑 + `seeds.md` 汇总。
- 验收：不影响 90/90 流守卫；不改变既有 kind 的生成路径。

#### 4.6.3 M1：文本探针 + 新集合（✅ 2026-10-27 完成）

**完成情况**
- 落盘 5 个脚本：`probe_milvus_analyzer.py`、`probe_milvus_analyzer_schema.py`（写探针，自清理）、
  `probe_milvus_fts.py`、`probe_milvus_text_match.py`、`probe_milvus_text_profile.py`；
  证据 `output/m2_analyzer_probe.txt`、`m2_analyzer_schema_probe.txt`、`m2_fts_probe.txt`、
  `m2_text_match_probe.txt`、`m2_text_profile_probe.txt`。
- 新集合 `vdbfuzz_p2_fts`：1200 行，`text`(standard)+`text_en`(english) 双字段、双 BM25、
  双 `enable_match`；建立脚本 `scripts/prepare_fts_collection.py --reset`。
- **关键修正**：schema 的 analyzer 键必须是 `analyzer_params`；`analyzer` 被静默忽略（写探针 5 变体）。
  `milvus_setup` 与 `milvus_config_fts.json` 已固定；新增 2 个测试。
- **闭环**：每字段抽样 24 个 token，`run_analyzer` 索引集合 == TEXT_MATCH == FTS，全部 `equal=True`；
  english 停用词不在索引里且 TEXT_MATCH 0。框架 `--profile` 的 `text_profiles` 接入放到 M3。
- 遗留：`analyzerNames` 静默忽略；`search` 载体的 TEXT_MATCH 未测；`type:"chinese"` 字段未复测。
- 结果写入 §3.9（改正 analyzer 表述）、§3.10（`run_analyzer`）、§3.11（新集合/画像）。

**原始步骤（已执行，保留供复现）**

**S1.1 `run_analyzer` 探针** — `scripts/probe_milvus_analyzer.py` → `output/m2_analyzer_probe.txt`
- 端点/字段：`POST /v2/vectordb/common/run_analyzer`、`text[]`（必填）、`fieldName`、
  `analyzerParams`（**字符串里的 JSON**）、`withDetail`、`withHash`、`analyzerNames`。
- 要测：`fieldName` 与显式 params 的差异（standard vs english）；多段文本对齐；重复文本一致；
  空串 / 空数组 / 缺 `text`；未知 field / collection；非法 `analyzerParams` / 未知 type；
  english/standard/jieba/chinese；offset 是字节还是字符；hash 宽度与稳定性；
  `withDetail` 开关不改 token 序列；`analyzerNames` 的作用。
- 输出：token 流样例 + 每个错误码一行，写进 §3.10（新增小节）。

**S1.2 FTS 探针** — `scripts/probe_milvus_fts.py` → `output/m2_fts_probe.txt`
- 在现有 `vdbfuzz_1026`（standard）与 `vdbfuzz_m1_full` 上各打一遍：`data` 形态、`annsField` 必须是
  BM25 输出场、metric 大小写、分数与 OR 语义、重复性、nq 分块、limit/offset、range 严格下界 + 反向 2042、
  空结果、未知参数、`limit=16384` 全量集合 == LIKE 集合、analyzer token 预测的并集 == FTS 返回集合。

**S1.3 新集合 `vdbfuzz_p2_fts`**（TEXT_MATCH 的唯一前提，不动现有集合）
- `milvus_config_fts.json` + `scripts/prepare_fts_collection.py`：1200 行；
  `id` Int64 PK、`embedding` 128 COSINE、`image_dense` 32 IP、`doc_id`/`price`/`category`、
  `text` VarChar(512) `enable_analyzer`(**standard**) + **`enable_match`** → `text_sparse` BM25、
  `text_en` VarChar(512) analyzer **english** + **`enable_match`** → `text_en_sparse` BM25。
- 建表非原子：先 `collections/has`，残留则 drop；失败清理并重试一次；建后校验行数/字段/索引/函数。
- 语料：~300 词池、zipf 分布；覆盖停用词、词干对（fox/foxes、run/running）、标点、引号/反斜杠、中文段；
  每个候选词 df ≥2，若干词 df 接近 1200。
- 若“一个集合两个 text→sparse 函数”被拒：回退为只建 `text`（standard + enable_match + BM25）单字段集合，
  把拒绝写进 §3.7；english 字段留到 M6。
- **不**把 `type:"chinese"` 作为生成目标；反向 range 对仍不默认生成（2042）。

**S1.4 TEXT_MATCH 探针** — `scripts/probe_milvus_text_match.py` → `output/m2_text_match_probe.txt`
- 在新集合上：`enable_match` 前置、大小写、OR、token 级、标点、停用词、词干（standard vs english 两字段对照）、
  非字符串 / 字段不存在 / 拼错函数名 2028、slop 0/1/2/负数、停用词位置、与标量/FTS 组合、range 互斥。

**S1.5 文本画像验证（关键闭环）**
- `MilvusSetupConfig.text_fields[]` 已增 `enable_match`、`analyzer_params`（S1.3 完成）；
- 画像闭环用独立探针 `probe_milvus_text_profile.py` 验证：批量 `run_analyzer`（每批 100 段，1200 行 12 次），
  建 `token → ids`，再对抽样 token 比对 TEXT_MATCH 与 FTS 集合；
- **框架 `--profile` 的 `text_profiles` 接入延后到 M3**（与 `StateProfile.text_sources`、FTS kind 一起落），
  避免 M1 就改生成/画像主路径；探针已经证明该数据结构可行。
- 验收：每字段 24 个 token，画像集合 == TEXT_MATCH == FTS；两字段全部 `equal=True`（已通过）。

**S1.6 入库**
- §3.9 修正 analyzer 表述；新增 §3.10 `run_analyzer`、§3.11 `vdbfuzz_p2_fts`（schema/语料/画像）；
- 探针脚本、输出文件、命令写进 §5 与 README 探针表。

**M1 出口**：五份 probe 输出齐全；新集合 1200 行可查；每字段 24 个 token 闭环通过；
`src/` 的生成/序列化路径零改动（只动了 setup 的 schema 参数）。

#### 4.6.4 M2：`run_analyzer` kind（✅ 2026-10-27 完成）

**完成情况**
- `QueryKind.ANALYZER` + `AnalyzerSpec`（`Vocabulary.analyzer`）；`QuerySpec` 增 `analyzer_texts`、
  `analyzer_field`、`analyzer_params`、`with_detail`、`with_hash`（均进 `_OPTIONAL_IDENTITY`）。
- 适配器走 `payload()` 通道；拒绝空文本/非字符串/field+params 冲突；`fieldName` 带 collection，
  `analyzerParams` 带 JSON 字符串。
- 生成：`DIMENSION_ANALYZER` + 独立 `seed:analyzer`；`--analyzer-rate` 默认 0；只在 random phase；
  文本池含空串/引号/反斜杠/中文/超长/标量画像值；字段选择器与 inline params 二选一。
- oracle：`analyzer_shape`、`analyzer_offsets`（UTF-8 字节偏移）2 条单响应；`analyzer_detail_equivalence`、
  `analyzer_hash_equivalence`、`analyzer_repeatability` 3 条 companion（受 `--oracle-rate`）。
- 实跑：`--analyzer-rate 1 --no-scheduling` 300 条 → **0 失败 / 0 违规**，`kind_counts={"analyzer":300}`；
  20 条 `--oracle-rate 1` 的 companion 全部 `checked` 且 0 违规。
- 守卫：90/90 + 90/90；`verify_random_domains.py` 增加 analyzer 域；574 tests。
- 额外：为单族实跑加入 `--no-scheduling`（也解决了 §4.3 的固定混合需求）。

**原始步骤（已执行，保留供复现）**

**S2.1 模型**：`QueryKind.ANALYZER`；`QuerySpec` 增 `analyzer_texts`、`analyzer_params`、`with_detail`、
`with_hash`（全部进 `_OPTIONAL_IDENTITY`，默认未设置不影响旧 `query_id`）；`AnalyzerSpec` + `Vocabulary.analyzer`。

**S2.2 适配器**：`/common/run_analyzer` 的 body；走 `payload()` 通道（与 SEARCH_AGG 同一条），`rows()` 返回空；
序列化前拒绝：空 `text` 列表、非字符串项、`analyzerParams` 不是字符串、`fieldName` 与 params 的冲突形态
（以 probe 为准）。

**S2.3 生成**：`DIMENSION_ANALYZER` + 独立 `seed:analyzer`；`--analyzer-rate` 默认 0；只在 random phase；
文本样本 = 画像文档 + 边界串（空串、引号、反斜杠、中文、超长）；三种形态（fieldName / english / jieba）。

**S2.4 oracle**：`analyzer_shape`、`analyzer_offsets`、`analyzer_detail_equivalence`、`analyzer_hash_equivalence`、
`analyzer_repeatability`、`analyzer_forms_equivalence`；没测过的字段一律先沉默。

**S2.5 接线 / 实跑**：CLI / `runconfig` / `runlog` / tests / 守卫；`--analyzer-rate 1` 300 条 →
0.1 混合 1000 条；0 失败 0 违规后更新 §2.1/§2.5/§3.10 + README。

#### 4.6.5 M3：FTS / BM25 kind（✅ 核心完成 2026-10-28）

**实现与实跑情况**
- 模型/适配器/生成/画像/oracle/CLI 全部落地：`QueryKind.FTS`、`FullTextSearchSpec`、
  `StateProfile.text_sources`/`text_profiles`、`MilvusProfiler.text_profiles()`（批量 `run_analyzer`）、
  `DIMENSION_FTS` + `--fts-rate`、`fts_containment`/`fts_row_count`/`fts_set_equality` + `fts_offset_window`。
- 离线验证：676 tests；RNG 守卫 90/90；域守卫新增 FTS 检查（1000/1000）。
- **实跑（2026-10-28）**：`run_config.fts.json` 300 条 → 0 失败 0 违规；2000 条 → 0 失败 0 违规；
  `kind_counts={"fts":300/2000}`、`vdb_code_counts={"0":...}`、`text_fields_profiled=1`、`text_tokens=1235`。
  证据：`output/fts-300/20261028T024128Z-random/summary.json`、
  `output/fts-2000/20261028T024347Z-random/summary.json`。
- **剩余可选项**（不影响 M3 核心完成）：`fts_score_additive`、prefix 窗口、hybrid 文本子请求
  `hybrid_score_exact` 解锁；做完后再考虑是否把 `fts_rate` 写进 full 配置。

**原始步骤（保留供复现）**

**S3.1 模型**：`QueryKind.FTS`；复用 `text`（查询串）与 `vector_field`（BM25 稀疏场），新增可选 `text_field`
（源字段；进 `_OPTIONAL_IDENTITY` + 冻结清单 + `test_models`）；`StateProfile` 增 `text_sources` 与
`text_profiles`。

**S3.2 适配器**：`FullTextSearchSpec` + `Vocabulary.full_text_search`；body：`data=[text]`、`annsField=sparse`、
`searchParams.metric_type=BM25`；序列化前拒绝：非 BM25 场、空文本、metric 不是 BM25、反向 range；
`similarity_metrics` 纳入 BM25（分数越大越相关），`ordering` 可复用；range 的严格下界**不能**复用
`range_bounds`，先沉默或单独写 `fts_range_bounds`。

**S3.3 生成**：`DIMENSION_FTS` + 独立 `seed:fts`；`--fts-rate` 默认 0；只在 random phase；查询文本 1–3 个 token；
limit 按 df 走（df−1 / df / df+1 边界）；可叠 filter / offset / nq。

**S3.4 oracle（五层）**
1. `fts_containment`：返回的每个 id 都在 `union(token→ids)` 里（画像完整时）；
2. `fts_row_count`：`len(rows) == min(limit, |union|)`（无 filter/offset、nq=1）；
3. `fts_set_equality`：`limit ≥ |union|` 时 id 集合逐元素相等；
4. `fts_ordering`：BM25 分数不升（同分不断言顺序）；
5. `fts_window`：`limit=k` 是 `limit=k+1` 的前缀；`offset` 窗口 == 无 offset 的同一段（先测重复性，稳定才开）。
外加 `fts_score_additive`：两单词分数之和 == 联合查询分数（companion；相对容差 1e-4，实测后调整）。

**S3.5 hybrid 文本子请求**：`hybrid_score_exact` 对 BM25 子请求解锁（weighted 用子分数、rrf 用秩）；
`hybrid_subset` 对文本子请求保持沉默条件（截断时不比）。

**S3.6 接线 / 实跑**：CLI / `runlog` / tests / 守卫；新建 `run_config.fts.json`；300 → 2000；
0 失败 0 违规后决定是否把 `fts_rate` 写进 full 配置；更新 §2.1/§2.4/§3/§7、README。

#### 4.6.6 M4：TEXT_MATCH / PHRASE_MATCH（新集合，3 会话）

**S4.1 模型**：`TextMatch(field, text)`、`PhraseMatch(field, phrase, slop)` 加入 `FilterExpression`；
`iter_leaves` 标记为不可模板化；`referenced_fields` 纳入。

**S4.2 三态求值**：`expressions.evaluate` 对文本谓词返回 `UNKNOWN`（新增哨兵），`constant_truth` 传播未知；
`check_filter` / companion 对 `UNKNOWN` 沉默而不是当成 False。非文本节点保持布尔路径，属性测试保证旧行为不变。
- 精确判定来源：画像里的 `id → tokens` 与查询串的 analyzer token；phrase 用 `withDetail` 的位置序列。

**S4.3 适配器**：`TextMatchSpec` + `Vocabulary.text_match`；渲染 `TEXT_MATCH(field,"x")` /
`PHRASE_MATCH(field,"a b",slop)`，字符串走既有转义表；序列化前拒绝：字段未开 `enable_match`、
非字符串字段、slop 越界、非法函数名（非法形态只在 invalid phase 发）。

**S4.4 生成**：`DIMENSION_TEXT_MATCH` + 独立 `seed:text_match`；`--text-match-rate` 默认 0；
形态：单词 / 多词 OR / phrase(slop 0..2)；否定与 query 端点是否支持由 probe 定，未测就不生成；
挂到 search、filtered_vector、query、hybrid 子请求（search_agg 的 filter 支持未测，先不挂）。

**S4.5 oracle**
- `text_match_containment`：返回行必须被 token 预测命中；
- `text_match_completeness`：`limit ≥ |预测集|` 且无 filter/offset 时集合相等；
- `text_match_matches_fts`：同一 token 的 FTS 全量集合 == TEXT_MATCH 集合（跨端点，最强）；
- `phrase_slop_monotone`：先用 probe 验证包含关系，成立后才开；`slop=0` 集 ⊆ `slop=1` ⊆ `slop=2`；
  phrase 命中 ⇒ 各 token 的 TEXT_MATCH 命中；
- `text_match_negation`（否定被 probe 确认后才开）：`not TEXT_MATCH` 的行必须预测不命中。
全部先过“画像完整 / 无截断 / 无否定子树”的门。

**S4.6 拒绝矩阵 + 实跑**：字段未 `enable_match` 1100、非字符串 1100、字段不存在 1100、`TEXTMATCH` 2028、
`slop=-1` 1100、空短语、纯停用词 → 0 行；只允许受控错误码；300 → 2000；更新 §3.9-B/§2.4/§7。

#### 4.6.7 M5：组合与深化（2 会话）

1. **组合拒绝矩阵**：新面 × 旧轴（grouping / range / search_agg / exprParams / offset / nq）只允许
   1100/1801/1802；出现 500/2042/部分成功即记 issue 草稿。
2. **`advanced_search` ≡ `hybrid_search`**：同一 body 发两个路径，逐行相等。
3. **range 单边/边界**：只有 `radius` / 只有 `range_filter` / 等值 / ±1e30；补执行 L2 的
   `RangeSearchSpec` 反向分支（§4.2）。
4. **`consistencyLevel` 5 值**：只读无并发写时各 level 结果一致；作为轴加入。
5. **header 轴**：`Accept-Type-Allow-Int64`、`DB-Name`、`Request-Timeout`；只做接受性与往返守恒。
6. **值保真矩阵**：int64 > 2^53、±2^63、JSON number、bytes 在 ids / exprParams / 聚合。
7. **faceted 深化**：`searchSize` 差分、`_key` 多字段排序、topHits 与 `_key` 交互。
8. **失败最小化器**：对 failures 做删叶子/降 limit（可选，单独脚本）。

#### 4.6.8 M6：数据模型面（排队）

顺序：StructArray 谓词 + 元素检索（一套 schema 两个方向）→ JSON/Array 谓词 → membership/roaring →
binary/raw sparse/fp16/int8 → functionScore（只做拒绝矩阵）。
每个方向都按 §6 的 10 步 checklist 单独走一遍；没有 probe 与客户端可重算的语义就只做拒绝矩阵。

#### 4.6.9 每个里程碑的通用验收（Definition of Done）

1. `python scripts\run_tests.py`：新增测试随功能走，数量只增不减；
2. `python scripts\verify_stream_stability.py`：90/90 + 90/90；
3. `python scripts\verify_random_domains.py`：全过，且新域有检查；
4. `--no-send` 干跑能生成新族/新轴，`kind_counts` 与特征覆盖到；
5. 实跑 300 → 2000：0 失败 0 违规（`expected_rejection` 单独计数）；
6. 证据归档：probe 输出、summary、failures；
7. 文档：§2（能力）、§3（事实）、§5（命令）、§7（日志）、README 同步；不新建 md。

#### 4.6.10 风险与回退

| 风险 | 触发条件 | 处置 |
| --- | --- | --- |
| analyzer 语义与索引不一致 | 画像预测集 ≠ TEXT_MATCH/FTS 实际集 | probe 逐字段确认；不一致就只做 containment 子集判定，差异写进 §3.7 |
| 两个 text→sparse 函数不受支持 | 新集合建表被拒 | 回退单 `text` 字段（standard + enable_match + BM25）；english 字段延后 |
| 新集合建表非原子残留 | 建表失败后 collection 仍存在 | prepare 先 `has` 后 drop；失败清理并重试一次 |
| TEXT_MATCH 与 FTS 集合不等价 | 跨端点检查出现差异 | 先按 §3.8 记“待确认”，不直接报 violation；必要时该检查沉默 |
| 三态求值回归旧检查 | 非文本查询出现 UNKNOWN | 属性测试覆盖旧节点；UNKNOWN 只在新节点出现；必要时按 kind 隔离 |
| 新维度推动旧 RNG 流 | 守卫 90/90 变化 | 新族独立 `seed:<family>` + rate=0 零消耗；先加守卫再写代码 |
| `query_id` 漂移 | 新可选字段默认值未进 `_OPTIONAL_IDENTITY` | 冻结清单 + `test_models` 同步；只允许“未设置不改变 id” |
| BM25 分数不稳定/同分序不稳 | 重复请求分数或顺序变化 | 只断言降序与集合，不断言同分序；必要时加容差 |
| 空集 `avg` 归因过宽 | 真实 bug 被 expected 掩盖 | 只归因 `limit=0` + `avg` + 1100 + `division by zero`；仍计数、仍归档 |
| 服务器中途不稳定 | 探针/实跑出现 transport 错误 | 探针 fail-fast；实跑按现有 transport 归因，恢复后重跑；不把 transport 记成 expected |

#### 4.6.11 负向探针（P0 附加，已完成 2026-10-28）

**动机**：合法查询偏向只能证明自洽；解析/planner/校验 bug 多半在“离合法只差一步”的输入上。

**实现**：
- `negatives.py`：12 个单点变异（`topk_zero/over/negative`、`offset_overflow`、`group_size_zero/over`、
  `group_with_range`、`filter_type_mismatch`、`unknown_filter_field`、`range_reversed`、
  `analyzer_bad_json`、`analyzer_unknown_field`），每个带实测 `expected_codes`。
- `QuerySpec.negative`/`expected_codes`（默认不在 identity 里）；`--negative-rate` 独立 RNG 流；
  `_with_id` 在所有 family 转换之后应用，`rate=0` 零消耗。
- `engine.classify_bug`：`serialization` / `transport` / `expected_negative` / `unexpected_acceptance` /
  `unexpected_error` / `server_error` / `unparseable_response` / `wrong_result` / `unexpected_rejection`；
  `expected_rejection` 对负向 case 返回 `negative:<case>`，预期拒绝不计 failed。
- `runlog`：`bug_class_counts`、`unexpected_acceptances`；`unexpected_acceptance`/`server_error`/
  `unparseable_response` 也计 failed。
- 配置：`run_config.negative.json`（300 条，`negative_rate:1`）。
- 实跑：300 条 → **286 expected / 14 个 acceptance 候选 / 0 serialization**；
  命中 §3.7-#11（query `limit=-1` 被接受）与 #12（filtered dense reversed range 返回 code 0）。
- 验收：`verify_random_domains.py` 增加 negative 域（1000/1000 有 case 与 expected codes）；
  守卫 90/90；676 tests。

#### 4.6.12 选择性带（P0-2，已完成 2026-10-28）

**动机**：合法 filter 大多落在“有值”区域，pushdown、range、聚合的边界在 0 行 / 1 行 /
10% / 50% / 100% 选择率上；用画像的精确 `counts` 才能稳定压到这些边界。

**实现**：
- `selectivity.py`：5 个带 `zero` / `one` / `small` / `half` / `all`；
  `zero` 用空 `in []`（实测 code 0、0 行），`one` 优先取 `count==1` 的值，
  `small`/`half` 对低基数走 `in` 列表、对高基数数值走 `<=` 阈值，
  `all` 低基数走全值 `in`、高基数走 `is not null`。
- `QuerySpec.selectivity`（默认不进 identity）；独立 `seed:selectivity` RNG 流；
  `--selectivity-rate` 默认 0；在 family 转换之后、负向探针之前替换 filter，并清掉旧 template。
- `runlog`：`selectivity_counts`；`run_config.selectivity.json`（300 条）。
- 实跑：300 条 → `zero/one/small/half/all = 60/70/56/53/61`，**2 个 `range_bounds`**：
  IP + `radius=0` + filter-all 返回 235 个 `-8.9e5` 量级分数；
  IP + `radius=1` + `is not null` 返回 18 个 `<1` 的分数。两者都属于 §3.7-#3 的
  filtered-range 家族，不是新 bug；选择性带可以作为该缺陷的稳定回归信号。
- 验收：`verify_random_domains.py` 增加 selectivity 域（1000/1000 有带且 filter 非空）；
  守卫 90/90；676 tests。

#### 4.6.13 跨端点差分（P0-3，已完成 2026-10-28）

**动机**：同一个 filter 在 `/entities/search` 和 `/entities/query` 上必须给出一致的 id 集合；
search 可以因 limit/offset 少返回，但绝不能返回 query 不选中的行。这条关系不需要
ground truth，也不依赖近似 top-k 的前缀稳定性。

**实现**：
- `query_filter_companion_for`：对带 filter 的 `VECTOR` / `FILTERED_VECTOR` 生成同一 filter 的
  `QUERY` companion，`outputFields=[id]`、`limit=0`（全部匹配行），清掉 grouping/聚合/range/
  template/vector 等搜索轴；常量 true 和 negative probe 不生成。
- `check_search_query_subset`：逐块检查 search 的每个 id 都在 query 结果集合里；空 search
  块对任意 query 结果都兼容。
- `engine` 在 template/grouping 之后接管该分支；`checked` 记录 `search_query_subset`。
- 实跑：300 条、`oracle_rate=1` → 0 失败 0 违规；40 条审计跑中 8 次实际执行该检查。
- 验收：676 tests；守卫 90/90；域守卫不变。

#### 4.6.14 已知修复 issue 隔离（2026-10-31）

**动机**：hybrid 空结果 1805 和 query `limit=-1` 已提 issue 且上游已修复；当前 3.0.3
实例仍是旧构建，继续把它们算作 `failed` 会让每次混合跑都带固定噪声。

**实现**：
- `engine.known_issue()` 识别两个 shape：
  - `hybrid_empty_result_1805`：`HYBRID` + `code 1805` + `type of primary key` 消息；
  - `query_negative_limit_accepted`：`QUERY` + negative case `topk_negative` + `limit < 0` +
    `code 0`。
- outcome 记录 `known_issue`；`runlog.is_failure` 在 adapter/transport/oracle 都正常时放行；
  summary 增加 `known_issue_counts`、`known_issues`、`report_known_issues`。
- `--report-known-issues` 可关闭隔离，用于升级构建后验证是否真修复。
- 实跑：1000 条 mixed `failed` 从 11 降到 4；`known_issues=7`
  （5 hybrid 1805 + 2 query limit），剩余 4 条全是 filtered-range。

#### 4.6.15 M4 核心：TEXT_MATCH / PHRASE_MATCH（2026-10-31，进行中）

**动机**：文本谓词是 `enable_match` 字段上的新语法，不是新端点；需要同时验证语法、载体和
token 集合。

**实现**：
- `TextPredicate`（field/text/slop）挂在 `QuerySpec.text_predicate`；adapter 用
  `TEXT_MATCH(field, "text")` / `PHRASE_MATCH(field, "text", slop)` 与 scalar filter 以 `&&`
  组合；文本作为 quoted literal 转义，不进入表达式语法。
- `StateProfile.match_fields` 由 setup config 的 `enable_match` 派生；`--text-match-rate`
  独立 RNG 流；载体为 vector/filtered vector、query、FTS（3 类）。
- oracle：`text_match_containment`、`text_match_set_equality`、`phrase_match_containment`、
  `phrase_match_set_equality`；TEXT_MATCH 在无 scalar filter/offset 且 limit 覆盖 df 时做精确集合；
  PHRASE slop 0 用 `id_tokens` 相邻对做精确集合，slop>0 仍用 token union 必要条件。
- 新增跨端点 `fts_text_match_equivalence`：同一 filter 下 BM25 与 `TEXT_MATCH` query 的 id 集合
  相等（无 offset、page 覆盖时精确，否则 BM25 子集）；`run_config.fts_m4.json` 在 100 条上
  验证 92 次检查、0 违规（40 条审计中 37 次实际执行）。
- 新集合 `vdbfuzz_m4`：`milvus_config_m4.json`（只保留 128d COSINE embedding、双
  `enable_match` 文本场、双 BM25 function；无 1026 的持久化 `image_dense_idx`），
  `scripts\prepare_fts_collection.py --config milvus_config_m4.json --reset` 创建，1200 行；
  证据 `output/m4_prepare.txt`。
- 实跑：`run_config.textmatch.json` 已切到 `milvus_config_m4.json`，300 条 →
  175 filtered_vector / 65 fts / 60 query，`code 0` 全部成功，**0 failed / 0 violations**；
  不再受 filtered-range 干扰。
- 验收：676 tests；stream 90/90；域守卫不变。

#### 4.6.16 P0 状态写后读最小闭环（2026-11-02）

**动机**：只读静态集合已接近饱和；写后读打开 growing/sealed segment、delete/upsert、reload 的可见性路径。

**实现**：
- `statefuzz.py`：`StateLedger` 维护应存在的 id/字段；`StateFuzzer` 顺序执行
  `insert / delete / upsert / flush+reload / read-only`，每步用 `count(*)`、按 id query、
  filtered search 检查。
- 字段级校验：按 id 拉回 `embedding/doc_id/price/category`，逐字段比较；vector 用
  `1e-5` 容差。upsert 写错字段会在这里暴露。
- 并发：`--workers N` 每轮并发提交 N 个**互不重叠**的写，barrier 之后统一提交 ledger 并读；
  barrier 模式不声称 read-during-write 线性化，后者由 `--readers` 单独覆盖。
- 同 key 冲突：`--conflict-every N` 每 N 轮用两个并发 upsert 写同一个 id，最终行必须完整等于
  两个版本之一（不能混合 price/category/vector），并继续要求 count=1。
- read-during-write：`--readers N` 在插入期间启动 N 个 Strong reader；读开始前已 ack 的 id 必须可见，
  不能出现未 ack 的 phantom id；只有**不重叠**的读才检查 count 单调，重叠读不作单调断言（否则会把
  合法并发顺序误报）。已修过一次这种框架误报。
- 混合 read-during-write：`--readers N --read-mode mixed` 在 insert/delete/upsert 期间读
  `id/doc_id/price/category`，把每个读的区间映射到操作前后的 prefix state；快照必须等于其中一个
  合法 prefix，能抓 delete 后仍可见、upsert 字段回退/混合。
- compact/partition：`--compact-every N` 触发 `/collections/compact` 后继续 ledger 检查；
  `scripts/state_lifecycle.py` 单独验证 partition create → load → insert → partition query →
  `_default` 不泄漏 → release/drop。
- stats/count/query 三向：`count(*)` 与 query distinct id 数必须精确等于 ledger；`get_stats`
  只做 advisory（fresh collection 可能返回 0；正值低于 logical 记 warning，不当硬失败），
  避免把统计延迟误报成 bug。
- consistency：`--consistency Strong|Session|Bounded|Eventually`；Strong 立即精确检查，
  其余在超时内轮询到收敛；REST 没有持久 session id，Session 也按弱一致轮询。
- `scripts/state_fuzz.py`：`--config milvus_config_state.json --reset --operations 100 --seed 7`；
  `milvus_config_state.json` 新建 `vdbfuzz_state`（300 行，32d COSINE，专用 collection）。
- `--workers N` 表示每轮并发 N 个 disjoint 写；`--operations` 是轮数，因此总写数可能少于
  `operations × workers`（read-only 轮不写）。`--consistency` 控制 query/search 的
  `consistencyLevel`；`--settle-seconds` 同时作为 flush/load 等待和弱一致轮询的最小超时基数。
- 报告：成功写 `output/state-fuzz/<UTC>-seedN.json`（`ok: true`，含 `stats_last`/`stats_warnings`）；
  失败写 `output/state-fuzz/<UTC>-seedN-failed.json`（`ok: false`，含 `error`、`history`、`checks`、`alive`），
  stderr 同时打印 `step ... expected/actual`。
- `flush+reload` 对 rate limiter（0.1/s）带 10–40s 退避重试。
- 实跑：字段/冲突/stats 版 Strong 100 ops/101 checks（20 次 conflict）、Bounded 50/51、
  Eventually 30/31、Session 30/31，全部 0 mismatch；insert read-during-write 50 ops/readers=2
  （83 snapshots）、100 ops/readers=3（221 snapshots）；mixed read-during-write 50 ops/readers=2
  和 100 ops/readers=3；compact 20 ops/2 workers；partition probe 1 行——全部 0 violation。
  `get_stats` 在该 fresh 集合上返回 0，按 advisory 处理。报告在 `output/state-fuzz/`。
- 当前限制：mixed read 只验证 prefix-state 集合/标量字段，不含 vector 字段；compact 只检查逻辑
  状态不变，不验证后台 compaction 是否真正完成；partition 只做单分区、单次 create/load/drop；
  多 segment 会话和 delete/upsert 的完整线性化仍未做。

#### 4.6.17 数据分布/schema 矩阵第一版（2026-11-02，config 驱动）

**动机**：同一 schema、同一查询在不同数据分布上会打开空集合、单行、tie、NULL、高基数、
多 segment 的边界；这些路径只读生成器覆盖不到。

**config 驱动**：
- `MilvusSetupConfig` 新增 `dataset.distribution`（`uniform` / `ties` / `nulls` /
  `all_null` / `skewed` / `high_card`）、`dataset.nullable_fields`、`dataset.flush_batches`；
  preparer 按这些字段生成/建 nullable 列，并在每批后 flush。
- `scripts/prepare_dataset.py --config <cfg> --reset` 负责建集合；8 个配置文件
  `milvus_config_matrix_{empty,one,ties,nulls,all_null,skewed,high_card,multi_segment}.json`。
- `all_null`：nullable 标量/JSON/Array 全部 NULL，专打空结果/聚合/NULL 过滤。
- `skewed`：90% 行落同一个 `hot` 组，10% 为 `rare-{id}`，专打 group size、count、limit、
  aggregation 的大组边界。
- 对应 run config：`run_config.matrix_high_card.json`、`run_config.matrix_nulls.json`；
  换集合只需改 `config` 指向另一个 matrix config，或命令行 `--config` 覆盖。
- 实跑：
  - high_card 300 条 → 0 failed / 0 violations；
  - nulls 300 条 → 0 failed / 0 violations（修复 oracle 后）；
  - empty 100 条 → 0 failed / 0 violations。
  - `all_null` / `skewed` 的集合由 workflow 覆盖；最后一次完整 prepare 时目标 Milvus
    不可达，尚未取得 live 结果。
- GROUP/AGG 边界：`run_config.matrix_group.json`（`group_rate=1`、`query_agg=1`、
  `search_agg=0.5`）在 high_card/nulls/empty 各 100 条：全部 0 failed。
  - NULL key bucket 的 `metrics` 为空；允许缺 alias（非 null key 仍严格）。
  - group `orderBy` 的 key 含 NULL 时跳过比较，避免 int/None 崩溃。
  - 空集合的 grouped `avg` 也返回 1100 division-by-zero，归为既有 empty-avg 服务端行为，
    不当作新 bug。
- NULL 聚合观察：`searchAggregation` 对 **key 为 null** 的 bucket 返回空 `metrics`；
  `search_agg_metric` 已允许“null key 缺 alias”，非 null key 缺 alias 仍是 violation。
  这不是 Milvus bug，是 null 组的输出形态。
- 快速自包含探针仍保留：`scripts/schema_matrix.py --variant all`（会临时建/删 6 个集合）。

**当前限制**：StructArray / binary/sparse/fp16/int8 尚未接入；跨变体差分还未覆盖；
matrix schema 无 text/hybrid 字段，因此 run config 关闭了 `fts/analyzer/hybrid/text_match`。

#### 4.6.18 JSON / Array 列（2026-11-03）

**实现**：
- `MilvusSetupConfig` 新增 `dataset.json_fields`（nullable JSON）和 `dataset.array_fields`
  （`{"tags": "string", "nums": "int"}`，nullable Array，max_capacity 8）。
- preparer 生成确定性的 JSON（`color/n/nested`）和 string/int 数组；nulls distribution
  下奇偶行分别 null/非 null。
- `milvus_config_matrix_json_array.json`：1200 行 high_card + `meta` / `tags` / `nums`。
- `scripts/json_array_probe.py` 先从存储行计算期望，再验证 10 个谓词：
  `meta["color"]`、`meta is null`、`meta["n"]`、`array_contains`、`array_length`、
  `tags[0]`、`nums[0]`；10/10 通过。
- 通用 matrix run 的 100 条也 0 failed；JSON/Array 列不参与当前 generator 的 filter，
  这一步先验证 schema/storage/predicate，不声称生成器已覆盖这些语法。

**当前限制**：StructArray、`element_filter`、`MATCH_ANY/ALL`、数组/JSON 的 null 比较矩阵
尚未接入；generator 还不生成 JSON/Array 表达式。

#### 4.6.19 跨变体差分：single vs multi-segment（2026-11-03）

**实现**：
- `scripts/cross_variant_probe.py` 比较 `matrix_high_card`（单 segment）和
  `matrix_multi_segment`（4 批 flush）：
  - `count(*)` 和完整 id 集必须相等；
  - `groupByFields=["category"]` 的 group count 必须相等；
  - vector search 的返回数不超过 limit，id 必须在逻辑集合内。
- 实跑：`rows=1200/1200`，`search=100/100`，`overlap=100`，0 problem；
  报告 `output/cross-variant-probe.json`。
- 这一步只验证“同逻辑数据、不同 segment 布局”的精确查询一致性；search 近似结果不做全等断言。

#### 4.6.20 一键数据矩阵流程（2026-11-03）

**实现**：`scripts/data_matrix_full.py`，一条命令跑完：
1. 按 9 个 matrix config 重建并 load 集合（empty/one/ties/nulls/all_null/skewed/high_card/multi_segment/json_array）；
2. 通用 matrix workload：high_card / nulls / all_null / skewed / empty / one / ties；
3. group/agg workload：high_card / nulls / all_null / skewed / empty；
4. `json_array_probe.py` 10 个谓词；
5. `cross_variant_probe.py` single vs multi-segment；
6. 最后 release 9 个 matrix 集合。

```powershell
python scripts\data_matrix_full.py --count 100
```

**实跑**：`--skip-prepare --count 5` 的旧 8-workload 版本全流程 0；加入 all_null/skewed
后尚未在存活实例上重跑（目标 Milvus 在最后一次验证时不可达）。报告分布
`output/data-workflow/`、`output/json-array-probe.json`、`output/cross-variant-probe.json`。
**限制**：StructArray 尚未接入；JSON/Array 表达式尚未进入 generator。

#### 4.6.21 Coverage 审计 + family 聚焦配置（2026-11-04）

**动机**：只看 `kind_counts` 不知道 group/expr/range/nq 等修饰维度是否真的出现；all-family
一条 run 的广度也不等于每族深度。

**实现**：
- `summary.json` 新增 `coverage_counts`：`filtered`、`grouped`、`query_grouping`、
  `query_aggregation`、`expr_params`、`offset`、`range`、`text_predicate`、
  `search_aggregation`、`negative`、`selectivity`、`hybrid_subrequests`、`nq_gt1`、`analyzer`。
- 聚焦配置：`run_config.hybrid_m4.json`、`analyzer_m4.json`、`search_agg_m4.json`、
  `query_agg_m4.json`，各自 family rate=1，其余 family=0；保留 `negative/selectivity` 的边界。
- 推荐两层：
  - 广度：`run_config.all_m4.json --count 2000`；
  - 深度：四个 focus config 各 300–500 条。
- 注意：matrix schema 没有 text/sparse，不能生成 hybrid/FTS/analyzer；这些 focus config
  使用 `milvus_config_m4.json`。
- 当前目标 Milvus 不可达，focus config 只完成文件/测试，未取得 live 结果。

#### 4.6.22 语义等价 filter 差分（2026-11-04）

**动机**：随机 filter 只换内容，仍可能只覆盖同一 parser/优化器路径；需要“同语义、不同语法”的差分。

**实现**：
- `expression_algebra.py`：`equivalent_filter_variants()` 生成
  double-negation、`and/or` 交换、De Morgan、`in`→OR、`not in`→AND、
  `not(eq)`→`ne`、`not(in)`→`not in`、`not(is null)`→`is not null`、同层 And/Or 展平等重写；
  每次递归最多两层，去重。
- `QuerySpec.equivalent_filter` 保存重写；独立 RNG `seed:expr_equiv`；`--expr-equiv-rate` 默认 0，
  rate=0 不消耗 RNG。
- engine 对原 filter 和重写各发一条 scalar-query companion（`limit=0`，只保留 filter），
  用 `check_filter_equivalence` 比较 id 集合；不一致是 `filter_equivalence` violation。
- 空结果也继续做等价检查：之前主查询 0 行会提前返回，现在只要带 `equivalent_filter`
  就仍执行 companion。
- `run_config.expr_equiv_m4.json`（rate=1，scalar/query-agg 为主）用于定向验证。
- 验收：676 tests；stream 守卫默认 0 不变。
- live 100 条：`coverage_counts.filter_equivalence=76`，实际执行 `filter_equivalence=76`
  （空结果修复后 76/76），0 个等价性 violation；`check_counts` 也记录 76。
  早先一个 `offset_window` 是 ANN 分页顺序抖动（手工重放返回 [333]，与 window 一致），
  不是表达式问题。
- `summary.check_counts` 按 oracle 名称统计实际执行次数，用来确认 companion 是否真的跑了；
  本次 `filter_equivalence=76` 与 coverage 对齐。

**限制**：只覆盖 scalar filter；`filter_template`、text predicate、negative probe 会跳过；
JSON/Array/StructArray 表达式尚未接入。

#### 4.6.23 P1：literal / value chaos + 拒绝矩阵（2026-11-05）

**实现**：
- `--literal-chaos-rate`：按独立 RNG 从 adversarial literal corpus 抽取 filter 字面量；
  语料含单双引号、反斜杠/尾反斜杠、换行/tab/CR、Unicode/emoji、`%`/`_`、方括号、
  JSON-like、注入-like、NUL escape、120 字符长串；整数字面量含 INT64 边界。
- `LiteralChaos` 进入 `QuerySpec.literal_chaos`，`summary.coverage_counts.literal_chaos`
  可审计；rate=0 不消耗 RNG，stream 守卫不变。
- `scripts/literal_rejection_probe.py`：9 个边缘/非法字面量矩阵：
  - 期望 code 0：超长 varchar、尾反斜杠、空 `in []`、Unicode、NUL escape；
  - 期望 code 1100：类型不匹配、INT64 overflow、未闭合引号、`in` 元素类型错误。
- 实跑：literal chaos 500 条，coverage `literal_chaos=434`，0 failed / 0 violations；
  拒绝矩阵 9/9 符合预期（`output/literal-rejection-probe.json`）。
- 目标 Milvus 当前可用；M4 collection loaded。

**限制**：语料是“可解析/边界”而非系统性非法注入；JSON/Array/StructArray 字面量
和类型强制转换矩阵尚未接入。

#### 4.6.24 P2：搜索侧数据扰动（2026-11-05）

**实现**：
- `--search-chaos-rate`：独立 RNG，控制 query vector / nq / search params 三类扰动。
- vector 模式：全 0、全常量、单位向量、±1e6 极端、稀疏单点、交替 ±1。
- nq：2–6 个额外向量，并随机复制第一个向量，专门覆盖 batch block/reduction。
- params：从 backend pool 抽 2–4 个索引参数，再加一个合法 range pair；
  adapter 仍会做 `ef >= limit` 等边界收敛。
- `QuerySpec.search_chaos` + `summary.coverage_counts.search_chaos` 可审计；
  rate=0 不消耗 RNG，stream 守卫不变。
- 实跑：500 条 search-chaos，`search_chaos=500`、`nq_gt1=402`、`range=364`，
  0 failed / 0 oracle violation；`run_config.search_chaos_m4.json`。
- 报告：`output/search-chaos-m4/`。

**限制**：params corpus 以合法组合为主；非法/冲突参数矩阵、JSON/Array 搜索、binary/sparse
向量尚未接入。

#### 4.6.25 P2：search-param 接受/拒绝矩阵（2026-11-05）

**实现**：`scripts/search_param_matrix.py`，18 个边界 case，按实际返回码建立矩阵：

- 合法 baseline、`ef` 过大、`nprobe/search_list`（AUTOINDEX/HNSW 不相关）、未知参数：code 0；
- `ef` 低于 top-k / 0 / 负 / bool、`refine_k` 0/负、反向 range：**2042**；
- 单独 `range_filter`：**1100**；
- `radius` 传字符串：**2001**；
- `ef` 传数字字符串 `"64"`：**code 0，suspicious**（数值字符串被接受，待 triage）。

实跑：18/18 与当前矩阵一致，1 个 suspicious warning；报告
`output/search-param-matrix.json`。

**限制**：这是“当前行为矩阵”，不把 accepted-but-suspicious 直接算 bug；不同 index type 的
参数相关性不在此矩阵内。

---

## 5. 运行手册

```powershell
# 0) 自检（离线）
python scripts\run_tests.py                 # 676 OK
python scripts\verify_stream_stability.py   # 90/90 + 90/90
python scripts\verify_random_domains.py     # 全过

# 1) 干跑（不发送，检查七个族的 body 是否都出得来）
python -m vdbquerygen --run-config run_config.full.json --count 5 --no-send --no-profile

# 2) 全族 2000 条（推荐；约 3.5 分钟）
python -m vdbquerygen --run-config run_config.full.json

# 3) 一万条（约 17–18 分钟）
python -m vdbquerygen --run-config run_config.full.json --count 10000 --output-dir output/full-random-10k

# 4) 换 seed / 多 seed
python -m vdbquerygen --run-config run_config.full.json --seed 7

# 5) 只打某一族（其余 rate=0）
python -m vdbquerygen --config milvus_config_1026.json --phase random --count 200 --send --profile `
  --scalar-query-rate 0 --group-rate 0 --hybrid-rate 0 --search-agg-rate 1

# 5b) 纯 analyzer（--no-scheduling 固定族占比；300 条约 30 s）
python -m vdbquerygen --config milvus_config_1026.json --phase random --count 300 --send --no-scheduling `
  --analyzer-rate 1 --scalar-query-rate 0 --group-rate 0 --hybrid-rate 0 --search-agg-rate 0 `
  --query-agg-rate 0 --expr-param-rate 0 --output-dir output/analyzer-300

# 5c) 纯 FTS/BM25（需要 --profile 才有 token 索引；300 条约 1 min）
python -m vdbquerygen --run-config run_config.fts.json

# 5d) 负向探针（300 条，预期拒绝单独计数；看 bug_class_counts / unexpected_acceptances）
python -m vdbquerygen --run-config run_config.negative.json

# 5e) 选择性带（300 条；zero/one/small/half/all，看 selectivity_counts 与 oracle_violations）
python -m vdbquerygen --run-config run_config.selectivity.json

# 5f) TEXT_MATCH / PHRASE_MATCH（300 条；3 个载体，需要 enable_match 集合）
python -m vdbquerygen --run-config run_config.textmatch.json

# 5g) 全特性混跑（1500 条；7 family + negative/selectivity/text_match，0 failed 基线）
python -m vdbquerygen --run-config run_config.all_m4.json

# 6) 文本面（M1 证据；prepare 是写操作，其余探针只读）
python scripts\prepare_fts_collection.py --reset > output\m2_fts_prepare.txt 2>&1
python scripts\probe_milvus_analyzer.py        > output\m2_analyzer_probe.txt 2>&1
python scripts\probe_milvus_analyzer_schema.py > output\m2_analyzer_schema_probe.txt 2>&1
python scripts\probe_milvus_fts.py             > output\m2_fts_probe.txt 2>&1
python scripts\probe_milvus_text_match.py      > output\m2_text_match_probe.txt 2>&1
python scripts\probe_milvus_text_profile.py    > output\m2_text_profile_probe.txt 2>&1
```

**读结果的顺序**：`index.md`（跨 run 汇总）→ `summary.json` 的
`failed` / `oracle_violations` / `kind_counts` / `vdb_code_counts` / `expected_rejections`
→ `failures.json` 逐条归因（请求是否合法？空集？已知行为？）。

**性能参考**（实测，1026 集合）：`latency_ms` 均值 ≈ 70–110 ms/请求；
200 条 30 s、600 条 57 s、2000 条 210 s、10000 条约 17–18 min。
`--oracle-rate` 越高越慢（hybrid 会重放 2–3 个子请求）。

---

## 6. 新增一个族的 checklist

1. **探针先行**：`scripts/probe_milvus_<family>.py` → `output/m2_<family>_probe.txt`；
   wire/语义/预算/错误码写进本文件 §3，再写代码。
2. `models.py`：新 kind / 规格 dataclass / `_OPTIONAL_IDENTITY` 条目。
3. `adapters/base.py`：spec + `Vocabulary` 字段；`adapters/milvus.py`：序列化分支 +
   序列化前拒绝（非法组合、超预算、非法域），需要时加 `rows()`/`payload()`。
4. `randomgen.py`：新 `DIMENSION_*`、专属 `*_rng`、draw 方法（rate=0 零消耗、按画像与预算收敛）。
5. `generator.py`：`*_rate` 参数 + 校验 + 家族转换（放在 group/hybrid 之后，保持既有流不变）。
6. `oracles.py`：单响应检查 + 必要的 companion 构造与门条件（先写沉默条件）。
7. `engine.py`：kind 收窄、companion dispatch、payload 通道、失败归因。
8. `cli.py` / `runconfig.py` / `runlog.py`：flag、配置键、summary 字段。
9. 测试：models / adapters / generator / oracles / cli / runconfig / properties；
   更新 `scripts/verify_stream_stability.py` 的冻结清单与 `scripts/verify_random_domains.py`。
10. 实跑：小样本 → 多 seed → 完整族；0 失败 0 违规后写入本文件 §2/§3/§7，
    并更新 `README.md` 的族说明、oracle 表、探针表。

---

## 7. 变更日志

| 日期 | 变更 |
| --- | --- |
| 2026-10-20 ~ 21 | M1：grouping search 与 hybrid search 接入；418 tests；1805 空 hybrid 缺陷二分定位 + issue 草稿 |
| 2026-10-22 | P0-1 query 聚合 + groupBy + orderBy；P0-2 `exprParams` 模板；P0-3（ids/get）实现后**回退**（oracle 无用） |
| 2026-10-24 | `--run-config`；修 `ef<k`（2042）、`refine_k<1`、`prefix` 假阳性（`topk_prefix_stable=False`）；503 tests |
| 2026-10-25 | 空集 `avg` 判定为服务端行为（不报 issue），删除 repro；range+filter 越界整理为 issue 草稿 |
| 2026-10-26 | **faceted search 族**接入（SEARCH_AGG、8 条 oracle、预算模型）；`run_config.full.json`；2000 条全族 0 失败 0 违规；10000 条旧配置 9 失败（全部空集 avg） |
| 2026-10-27 | 合并五份旧文档为本文件；547 tests；确定“本文件单一事实来源”的更新规则 |
| 2026-10-27 | 新增 §4.6 执行计划（M0–M6）：离线硬化 → `run_analyzer` → 文本事实/集合 → FTS kind → TEXT_MATCH → 组合/数据模型；记录目标不可达与 `run_analyzer` 提前的排序取舍 |
| 2026-10-27 | **在线修订**：目标恢复（300 条基线 0 失败 0 违规）；空集 `avg` 归因落地（552 tests，10k 归档 9/9）；主线改为 M1 探针+新集合 → M2 `run_analyzer` → M3 FTS → M4 TEXT_MATCH；预检发现现有 `text` 实为 standard analyzer、TEXT_MATCH 需 `enable_match` 新集合 |
| 2026-10-27 | **M1 完成**：5 个文本探针（analyzer / analyzer-schema / fts / text_match / text_profile）+ `vdbfuzz_p2_fts`（1200 行、双 analyzer、双 BM25、`enable_match`）+ 画像闭环（24 token/字段全等）；修正 schema 键为 `analyzer_params`（`analyzer` 静默忽略）；554 tests |
| 2026-10-27 | 空集 `avg` issue 草稿（`output/issue_avg_empty_division_by_zero.md`）：按 Milvus `bug_report.yaml`，查重到 #53204/#53206；**决定不提交**（同根因已有跟踪，PR #53206 仍未合并），等合并后用新构建复测；复现证据 `output/avg_empty_repro.txt` |
| 2026-10-27 | **M2 完成**：`run_analyzer` kind（`ANALYZER`、payload 通道、`--analyzer-rate`、独立 RNG、2+3 条 oracle）；`--no-scheduling` 加入；300 条纯 analyzer 0 失败 0 违规；574 tests；RNG 守卫 90/90 |
| 2026-10-27 | **M3 代码完成（实跑待目标恢复）**：`QueryKind.FTS`、`FullTextSearchSpec`、`StateProfile.text_sources/text_profiles`、`MilvusProfiler.text_profiles()`、`--fts-rate`、3 条单响应 + `fts_offset_window`；605 tests；目标 21:30 起不可达 |
| 2026-10-27 | 空集 `avg` 补 issue 草稿（`output/issue_avg_empty_division_by_zero.md`）：查重到 #53204/#53206，建议作为零行变体评论；复现证据 `output/avg_empty_repro.txt`；框架归因逻辑不变 |
| 2026-10-28 | **M3 FTS 实跑完成**：300 条 → 0 失败 0 违规；2000 条 → 0 失败 0 违规；`text_tokens=1235`；证据 `output/fts-300`、`output/fts-2000` |
| 2026-10-28 | **P0-1 负向探针完成**：`--negative-rate`、12 个 case、`expected_codes`、`bug_class`、`run_config.negative.json`；300 条实跑 286 expected + 14 acceptance 候选；676 tests |
| 2026-10-28 | **P0-2 选择性带完成**：`--selectivity-rate`、5 个带（zero/one/small/half/all）、`selectivity_counts`、`run_config.selectivity.json`；300 条实跑 2 个 `range_bounds`（均属已知 filtered-range 家族）；**确认 `query limit=-1` 是 REST 映射缺陷**（源码 + #19482 + 草稿 `output/issue_rest_query_negative_limit.md`） |
| 2026-10-28 | **P0-3 跨端点差分完成**：`search_query_subset`（filtered search ⊆ 同 filter 的 query id 集合）、`query_filter_companion_for`；300 条 oracle_rate=1 实跑 0 违规；676 tests |
| 2026-10-28 | **修复 mixed-10000 暴露的 4 类框架误报**：search_agg 的 `ef` 按 topHits 窗口抬高（消除 9 个 2042）、negative probe 不再跑 oracle（消除 3 个 FTS + 1 个 offset 假阳性）、hybrid score 改相对容差（消除 4 个 float32 假阳性）；1000 条 mixed 复跑 11 failed，只剩 hybrid 1805/query limit=-1/filtered-range |
| 2026-10-31 | **已知修复 issue 隔离**：`known_issue_counts` 把 hybrid 1805 与 query `limit=-1` 单独计数，默认不计 failed；`--report-known-issues` 可复原严格模式。1000 条 mixed `failed` 11→4，`known_issues=7`（5 hybrid + 2 limit），只剩 4 条 filtered-range；676 tests |
| 2026-10-31 | **filtered-range fresh 复测（已修正）**：同一 1200 行/同 schema 新建 `vdbfuzz_range_fresh` 后当时不复发；后续确认这是 **growing segment 假阴性**——未做 flush+release/load，查询没走 sealed index。2026-11-01 的 flush/reload 复现推翻了“持久化索引 artifact”的结论（见下条） |
| 2026-10-31 | **全特性 M4 集合/命令**：`run_config.all_m4.json` 在 `vdbfuzz_m4` 上 1500 条，7 family + negative/selectivity/text_match 全部启用；`failed=0`、`oracle_violations=0`，`known_issues=50`（45 hybrid + 5 limit）；修复 text predicate 下的 group/query aggregation 假阳性。676 tests |
| 2026-10-31 | **M4 核心接入**：`TextPredicate` + `TEXT_MATCH`/`PHRASE_MATCH` 渲染、`--text-match-rate`、3 个载体、`text_match_containment`/`text_match_set_equality`/`phrase_match_containment`；300 条实跑 0 文本谓词违规；676 tests |
| 2026-10-31 | **range_reversed 收紧**：只对无 filter/text predicate 的 vector 生成；避免 0 行 filter 触发服务端校验短路（旧 5 条 acceptance）。676 tests；all-m4d 剩余 2 条 filtered-range `range_bounds`（radius=0、COSINE、-0.005 边界） |
| 2026-10-31 | **M4 fresh 集合**：`milvus_config_m4.json` 创建 `vdbfuzz_m4`（1200 行，仅 128d embedding + 双 `enable_match` 文本场，无 1026 的 `image_dense`/range artifact）；`run_config.textmatch.json` 切到该集合，300 条 0 failed / 0 violations（175 filtered / 65 fts / 60 query） |
| 2026-11-01 | **未来扩展路线**：新增 `output/ROADMAP.md`（P0 状态写后读 / schema 数据矩阵 / JSON-StructArray / 协议 fuzzing；P1 端点-版本差分 / 迭代器 / M5；P2 覆盖率-最小化-CI），并在 §4 顶部链接。最新 1000 条 all-m4 的 1 条 `range_bounds` 经控制实验确认是 filtered-range 单边路径（`range_filter=3e38` 可消除、无 filter 不出现），不是框架 bug |
| 2026-11-01 | **filtered-range 复现闭环**：`vdbfuzz_range_restart2` fresh 集合上 create+load 0 条越界、release/load 无 flush 0 条、flush only 0 条、**flush+release/load 8 条低于 radius=0**（first `-0.005113402`），加 `range_filter=3e38` 后 0；证明不是旧索引 artifact。issue 草稿改为 submission candidate（`output/filtered_range_restart_repro.txt`） |
| 2026-11-02 | **P0 状态写后读 + 并发/consistency + 字段/冲突/stats + read-during-write + lifecycle**：`statefuzz.py`/`scripts/state_fuzz.py`/`milvus_config_state.json`；`--workers` barrier 写、`--conflict-every` 同 id 冲突、`--readers` insert/mixed 读竞争、`--compact-every`、`scripts/state_lifecycle.py` partition probe；676 tests |
| 2026-11-02 | **filtered-range 上游 triage**：维护者在 `harbor.milvus.io/milvusdb/milvus:3.0-20261101-9f875997` 独立复现，8 查询违规数 `[10,5,9,9,15,2,7,22]`；sealed HNSW_SQ/SQ4U/refine/FP16，FLAT 干净；issue 已 assign 给另一位维护者。本地 `issue_range_radius.md` 记录该状态，等 fix/nightly 验证 |
| 2026-10-31 | **M4 收尾**：phrase slop 0 用 `id_tokens` 相邻对精确集合；新增 `fts_text_match_equivalence`，`run_config.fts_m4.json` 100 条 92 检查 0 违规；拒绝矩阵沿用 `m2_text_match_probe.txt`。M4 核心完成 |
| 2026-11-02 | **数据分布/schema 矩阵 config 化**：`MilvusSetupConfig` 支持 `dataset.distribution` / `nullable_fields` / `flush_batches`；`scripts/prepare_dataset.py` 建集合；6 个 `milvus_config_matrix_*.json`；high_card/nulls/empty 实跑 0 failed；NULL-key bucket 缺 metric 视为合法输出形态。676 tests |
| 2026-11-03 | **config 化数据矩阵 + group/agg 边界**：`distribution`/`nullable_fields`/`flush_batches`、`prepare_dataset.py`、6 个 matrix config、`run_config.matrix_group.json`；null-key metric、NULL group order、grouped empty-avg 三处 oracle 修正；676 tests |
| 2026-11-04 | **数据分布补强**：新增 `all_null`（全部 nullable 字段 NULL）和 `skewed`（90% hot group）；新增 2 个 matrix config 并接入 workflow；entity 生成单测；676 tests。StructArray REST create/add 仍不兼容，未接入 |
| 2026-11-05 | **表达式等价 live 验证**：`run_config.expr_equiv_m4.json` 100 条；`filter_equivalence` coverage=76、实际执行 51、0 violation；新增 `summary.check_counts`；同 run 的 offset_window 抖动为 ANN 分页假阳性；676 tests |
| 2026-11-05 | **表达式等价加强**：新增 not(eq)/not(in)/not(is null) 与 And/Or 展平；空结果不再跳过 companion；live 100 条 `filter_equivalence` coverage=76、check=76、0 violation；676 tests |
| 2026-11-05 | **P1 literal chaos**：`--literal-chaos-rate` + adversarial corpus（引号/转义/Unicode/控制字符/长串/int 边界）；`literal_chaos` coverage；500 条 0 failed；`literal_rejection_probe` 9/9；676 tests |
| 2026-11-05 | **P2 搜索侧 chaos**：`--search-chaos-rate`（zero/constant/unit/extreme/sparse vector、2–6 nq、参数组合 + range pair）；`search_chaos` coverage；500 条 0 failed；676 tests |
| 2026-12-02 | **纯 fuzz 重构**：移除全部运行时 oracle/companion；主循环改为 60% fresh / 40% 从 `SentQueryQueue` 变异；新增 `transforms.py`/`mutations.py`/`queue.py`、`--mutate-rate`/`--queue-size`、`generation_counts`/`mutation_rule_counts`/`sent_queue`；删除 `oracles.py`、`--oracle-rate`/`--expr-equiv-rate` 与 20 个旧 run-config 键；751 tests |
