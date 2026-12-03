# 对话迁移摘要：VDBSmith querygen-framework

> 2026-10-22 ~ 2026-10-27 的会话交接文件。本次对话产生的零散 md 笔记已删除，内容全部并入本文件；
> 新会话只需读这一份即可继承上下文。
> **能力 / 实测事实 / 扩展计划的唯一文档是 [`output/FRAMEWORK.md`](output/FRAMEWORK.md)**
> （2026-10-27 合并了原 `search_surface.md`、`p2_plan.md`、`m1_support_matrix.md`、
> `m2_search_agg_support_matrix.md`、`next_steps.md`，五份旧文件已删除）。本文件只记会话上下文，
> 不再记录能力清单；两者冲突时以 `FRAMEWORK.md` 为准。

## 1. 环境与目标

- 工作目录：`C:\Users\lwx\Desktop\papers\codes\VDBFuzz\querygen-framework`
- 被测实例：Milvus **v3.0.3**，`http://172.29.7.236:19530`（REST v2）
- 测试集合：`vdbfuzz_m1_full`，1200 行
  - `id` Int64 主键；`embedding` 128 维 COSINE；`image_dense` 32 维 IP
  - `text`（VarChar + analyzer）→ `text_sparse`（BM25 稀疏场，hybrid 用）
  - 标量：`doc_id` int、`price` int、`category` string
- 本次目标：把 Milvus 3.0 的新搜索面接入框架，按 P0 优先级做三块：
  1. query 聚合 + `groupByFields` + `orderByFields`
  2. `exprParams` 模板过滤
  3. 主键 `ids` 检索 + `/entities/get`

## 2. 当前最终状态（最重要）

| 项 | 状态 |
| --- | --- |
| P0-1 query 聚合 | **已实现并保留**，实跑验证 |
| P0-2 `exprParams` | **已实现并保留**，实跑验证 |
| P0-3 主键两族 | **已完整回退**（用户认为其 oracle 没有作用），代码/测试/文档/探针/归档均已删除 |
| run-config 配置文件 | **已实现并保留** |
| 测试基线 | **495 tests OK**（`python scripts\run_tests.py`） |
| RNG 流 | generation 90/90、mutation 90/90 identical |
| 域检查 | `verify_random_domains.py` 全过 |

> 当前代码里**没有** `QueryKind.IDS` / `QueryKind.GET`、`--primary-key-rate`、`--primary-field`。
> 不要在仓库里寻找它们，也不要在未重新评估 oracle 设计前重新引入。

## 3. P0-1：query 聚合（保留）

### 实测 wire 事实（Milvus 3.0.3，脚本 `scripts/probe_milvus_query_agg.py`，证据 `output/m2_query_agg_probe.txt`）

| 项 | 结论 |
| --- | --- |
| 端点 | `POST /v2/vectordb/entities/query` |
| 聚合函数 | `count(*)`、`count(field)`、`sum`/`avg`/`min`/`max`（数值场）；`median` 不支持；`sum(varchar)` → 1100 |
| 分组投影 | 有 `groupByFields` 时 `outputFields` **只能**是分组键 + 聚合表达式，投影其他字段 → 1100 |
| `limit` | **组数**；`offset` 按组跳；`limit=0` = 全部组 |
| `orderByFields` | 普通行与分组键都支持；排序发生在 limit 之前；默认 `asc`；非法字段/方向 → 1100；**不支持按聚合别名排序**；`limit=0` 时 → 1100 `ORDER BY requires explicit limit` |
| `count(*)` + 其他聚合 | 无分组时不能分页：`limit>0` → 1100 `count entities with pagination is not allowed`，必须 `limit=0` |
| 空结果 | 分组为空 → `code 0, data []`；`sum/min/max` 空输入 → `null`；`avg` 空输入 → 1100 `division by zero`。**2026-10-25 用户判定：这是服务端特性/可接受行为，不算 bug**；相关复现脚本已删除，不再作为 Milvus 缺陷跟踪。 |

### 实现

- `models.py`：`QuerySpec.group_by_fields`、`QuerySpec.aggregations`（与既有 `order_by` 一起进 `_OPTIONAL_IDENTITY`，未设置不影响旧 query_id）。
- `adapters/base.py`：`QueryAggregationSpec`（body 键、函数域、两条分页规则），`Vocabulary.query_aggregation`。
- `adapters/milvus.py`：`_scalar_query` 渲染 `groupByFields` / 聚合到 `outputFields` / `orderByFields`；投影按实测规则重建；两条已知被拒形状在序列化前拒绝。
- `randomgen.py`：`query_extras()` 画三种形状——分组聚合 / 无分组聚合 / 纯排序；独立 RNG 流 `seed:aggregate`。
- `generator.py`：`query_agg_rate`；聚合转换在 random 阶段、仅作用于 QUERY 族。
- `oracles.py`：`query_group_unique`、`query_aggregate_value`（无分组精确重算；分组用可靠边界，能抓 int64 溢出类 bug）、`query_ordering`、`query_offset_window`（跨响应，仅有序时断言）。
- CLI：`--query-agg-rate`（默认 0）。

### 验证

- 80 条（seed 11）：修掉一次 oracle 误报后 **0 violation**；发现空 `avg` 1100。
- 200 条（seed 3，`--oracle-rate 1`）：**0 失败 0 violation**。
- 手工对拍：分页分组结果 == 更宽请求的组窗口；无分组 count/sum/avg/min/max 与 profile 重算逐项相等（1200 / 168385 / 140.3208 / 0 / 1194）。

## 4. P0-2：`exprParams` 模板过滤（保留）

### 实测 wire 事实（`scripts/probe_milvus_expr_params.py`，证据 `output/m2_expr_params_probe.txt`）

| 项 | 结论 |
| --- | --- |
| 占位符 | `{p0}` 合法，`{ p0 }` 也合法；`{}`、`{p-0}`、`{p.0}`、`{0p}`、`{{p0}}` 全部解析错误 |
| 可放位置 | 比较右值、`in`/`not in` 列表、`like` 模式；**不能**放字段名，**不能**放 `is null` 位置 |
| 类型绑定 | 按类型绑定，**不做表达式解析**：引号/反斜杠/换行是数据；int64 精确（`2^64` 越界才拒绝） |
| 值域 | int / float / bool / string / 同构数组；空数组、null、object、嵌套/混合数组 → 1100 |
| 参数集 | 缺参 → 1100 `the value of expression template variable name {x} is not found`；多余未引用参数被忽略；同名占位符可重复 |
| 端点 | search 与 query 两个端点都接受 |
| 等价性 | 模板版与字面量版**逐行相同**（比较、`in`、`like` 都验过） |

### 实现

- `models.py`：`TemplateSlot(leaf_index, name)`、`FilterTemplate(slots)`、`QuerySpec.filter_template`（可选身份字段）。
- `expressions.py`：`iter_leaves()`（生成端/适配器共用叶子序）、`leaf_capability()`。
- `adapters/base.py`：`FilterTemplateSpec`（body 键、名字语法、可模板化叶子），`Vocabulary.filter_template`。
- `adapters/milvus.py`：`render_milvus_template()` 按槽位渲染 `{p0}` 并收集类型化值；`_filter_body()`、`_attach_expr_params()`；空 `in`、`is null` 槽、非法/重复名字、越界索引、无 filter 的模板全部序列化前拒绝。
- `randomgen.py`：`filter_template()` 从可绑定叶子抽 1–2 个；独立 RNG 流 `seed:template`。
- `generator.py`：`expr_param_rate`；变异过滤器时丢弃旧模板。
- `oracles.py`：`template_equivalence`（同查询字面量版必须同结果；search 比 id 序列，query/聚合比行多重集）。
- CLI：`--expr-param-rate`（默认 0）。

### 验证

- 120 条（seed 21，模板率 1）：103 条带模板（75×1 槽、28×2 槽），**62 次等价检查 0 违规**；响应码 113×0、7×2042（既有 `ef<k`）。

## 5. P0-3：已完整回退（仅记录，不在代码中）

曾实现过：
- `QueryKind.IDS`：以主键已存向量播种的 ANN（每 id 一块、块首是自身、缺失 id 直接 1100、空/重复 id 拒绝、需要 `annsField`）。
- `QueryKind.GET`：`/entities/get` 按主键取行（返回现存子集、去重、忽略 filter/limit/offset、空数组合法）。
- 对应 `PrimaryKeySpec`、`primary_values` 画像、`--primary-key-rate` / `--primary-field`、5 条 oracle（块/自身/子集/精确/跨端点等价）。

回退原因：用户认为 **P0-3 的 oracle 没有作用**，要求“把 P0-3 所有的内容都回退”。已删除：
- 上述全部源码、测试、README 段落、探针脚本 `scripts/probe_milvus_primary_key.py`、证据 `output/m2_primary_key_probe.txt`；
- P0-3 的实跑归档 `output/p0-3-*`。

保留的可复用认知（若以后重做）：`ids` 不是“按 id 取行”，而是“以 id 的向量为查询做 ANN”；`get` 才是取行，且两端点语义不同。

## 6. run-config：运行参数配置化（保留）

新增 `--run-config FILE`，把这些参数从命令行移到 JSON：

```json
{
  "config": "milvus_config_m1.json",
  "phase": "random",
  "count": 200,
  "seed": 2026,
  "profile": true,
  "send": true,
  "oracle_rate": 0.5,
  "scalar_query_rate": 0.3,
  "query_agg_rate": 0.5,
  "expr_param_rate": 0.5,
  "output_dir": "output/run"
}
```

```powershell
python -m vdbsmith --run-config run_config.example.json
```

- **优先级：显式命令行参数 > 配置文件 > 内置默认值**。
- `--send` / `--profile` 支持 `--no-send` / `--no-profile` 覆盖配置文件。
- 可配置键还包括：`vdb`、`target`、`row_count`、`errors_only`、`coverage_file`、`group_rate`、`hybrid_rate`、`reversed_range_rate`、`collection`、`vector_field`、`dimension`、`metric`、`scalar_fields`、`output_fields`、`search_params`。
- 未知键、类型错误、越界比例、非法 `phase` 均以退出码 2 报错；`summary.json` 新增 `run_config` 字段。
- 实现：`src/vdbsmith/runconfig.py`、`cli.py` 的 `apply_run_config()`、`run_config.example.json`。

## 7. 常用命令

```powershell
# 全部单测
python scripts\run_tests.py

# RNG 流守卫 + 随机域检查
python scripts\verify_stream_stability.py
python scripts\verify_random_domains.py

# 用运行配置文件跑（默认会 send；临时干跑加 --no-send --no-profile）
python -m vdbsmith --run-config run_config.example.json
python -m vdbsmith --run-config run_config.example.json --count 20 --no-send --no-profile
```

## 8. 已知问题与待办（按优先级）

以下问题都有实跑证据，**不是** P0-1/P0-2 的功能缺陷；`output/p0-all/` 的 29 条失败已逐条归因：
20 条框架非法参数、7 条 oracle 假阳性、2 条 Milvus 缺陷。

### 8.1 `ef < k` 导致 2042（生成端，最高优先）

`search_param_pool["ef"]` 从 `(16,32,64,128,256,-1,0)` 抽，`limit` 独立抽到几百上千；HNSW 要求 `ef >= k` 且 `ef >= 1`。
修法：抽到 `ef` 后若 `ef < max(1, limit)` 就丢弃（或按 limit 过滤池）；`-1/0` 从 random 池移除，留给 `--phase invalid`。
注意：修它会改变 `search_params` 取值 → query_id 变化，属有意流变更，需同步更新 `verify_stream_stability.py` 的冻结值。

### 8.2 `refine_k = 0.5` 非法

池 `(1.0, 2.0, 4.0, 0.5)`，服务端要求 `>= 1.0`。改为 `(1.0, 2.0, 4.0)`。

### 8.3 `prefix` 检查是假阳性（框架自身）

近似索引 top-k 不保证前缀单调：`limit=2 [641,261]` 与 `limit=3 [641,1039,261]` 不构成前缀。本数据集复现率约 17%（9/53）。
建议：只在精确索引启用 `prefix`（`offset_window` 同风险），或删除。

### 8.4 range + filter 返回低于 `radius` 的行（index 状态特定异常；2026-10-25 决定不提 issue）

字段 `image_dense`（IP）、`radius=0.9`、带 filter 时，返回行里会出现 `distance < radius`；同一请求不带 filter 或 filter 命中全部行时正常。
**触发条件是“选择性 filter”**：`id == 1000`（单行）、`id in [1,2,3,4,5]`、`category == "alpha"`（305/1200）、`doc_id >= 14`（259/1200）都会泄漏；
`id != 1`、`id > 100`、无 filter 则正常。加任意合法的 `range_filter`（如 `3e38`）即修复，且它的数值不重要（`range_filter=0.91` 返回 0 行也正确）；`refine_k`/`level`/`search_list`/`nprobe`/`ignore_growing` 均无影响；**`ef` 会控制泄漏量**。

`ef` 证据（`category == "alpha"`、`radius=0.9`、`limit=2000`、query vector = q-249×10）：

| params | 返回行数 | `distance < 0.9` |
| --- | ---: | ---: |
| `radius + ef=16` | 95 | 0 |
| `radius + ef=64` | 109 | 0 |
| `radius + ef=256` | 134 | 0 |
| `radius + ef=1024` | 305 | 163 |
| `radius` only（默认 ef） | 305 | 163 |

小 `ef` 只够到界内候选；`ef=1024` 或默认 ef 会够到整个 filter 集，越界行被返回。**同数据/同查询在新建集合上无法复现**：AUTOINDEX、HNSW、HNSW_SQ+refine、HNSW_PQ+refine、IVF_SQ8、SCANN，带/不带 flush，`ef` 到 2000，都只返回界内行（alpha 恒为 142 行）。因此触发点在**已持久化的 index build/version/range 路径**，不是数据、schema 或请求；重建 index 可能修复（未验证，重建会破坏现场）。

最小证据：query vector = 归档 `q-249...` × 10、`filter: id == 1000`、`radius: 0.9`：
- radius-only → `code=0`，返回 `id=1000, distance=-34.781`（该行精确 IP = `-34.774014`，远低于 radius）；
- 加 `range_filter: 3e38` → `code=0`，返回 0 行。

源码链（Milvus `master`/3.0.x，Gitee 镜像）：
- `internal/core/src/index/vector/RangeSearchParams.cpp`：`CheckAndUpdateKnowhereRangeSearchParam()` 只在调用方给了 `RANGE_FILTER` 时才写入 `search_config[RANGE_FILTER]`；只给 `radius` 时只设 `RADIUS` + `RANGE_SEARCH_K=topk`。
- `internal/core/src/common/RangeSearchHelper.cpp`：`CheckRangeSearchParam()` 定义方向（IP/COSINE 要求 `range_filter > radius`，L2 要求 `range_filter < radius`）；`ReGenRangeSearchResult()` 只排序/截断，**没有 radius 参数，也不重新检查距离**。
- `internal/core/src/index/vector/VectorIndexReader.cpp`：`CheckAndUpdate...` → `native_index.RangeSearch(...)` → `ReGenRangeSearchResult(...)`；`internal/core/src/query/SearchBruteForce.cpp`、`SearchOnSealed.cpp`、`SearchOnGrowing.cpp` 同样只做 RangeSearch + ReGen。
- `internal/core/src/common/QueryInfo.h` + `query/PlanProto.cpp`：`SearchInfo.global_refine_enable_` / `search_topk_ratio_` / `refine_topk_ratio_`；PlanProto 注释写明“Read global refine config from proto (set by queryHook in Go side)”。AUTOINDEX 的 refine 阶段会重算最终距离，但 range 谓词只在 ANN/index 阶段用近似距离判过一次。
- knowhere `src/common/comp/brute_force.cc`：dense 路径的 `FilterRangeSearchResultForOneNq(...)` 只在 `cfg.range_filter.value() != defaultRangeFilter` 时执行；只给 radius 时该后置过滤被跳过。

结论：radius 作用在**索引的近似距离**上，refine 后返回的是**精确距离**；选择性 filter 走 filtered/brute-force 路径时，没有在 refine 后重新按 radius 过滤，于是 `distance < radius` 的行进入结果。加 `range_filter` 会触发后置过滤，同时把下界重新卡住，所以修复。
修法建议：在 `ReGenRangeSearchResult` / `VectorIndexReader` 返回前按最终距离重过滤；或在 `CheckAndUpdateKnowhereRangeSearchParam` 里为缺省 `range_filter` 填 metric 方向的极值。客户端规避：始终随 radius 发 `range_filter`（IP/COSINE 用 `3e38`，L2 用 `-3e38`）。复现脚本：`scripts/repro_milvus_range_radius.py`。

**导出问题（与 range bug 无关）**：Attu 的 `Export ended early: exported 0 of 1200 rows` 是因为它把 `text_sparse`（BM25 function output）也列进 `outputFields`；query 对该字段返回 `1100 not allowed to retrieve raw data of field text_sparse`。`outputFields: ["*"]` 不包含 function output，REST 导出正常；本次新增 `scripts/export_collection_rest.py`，已把 1200 行导出到 `output/m1_export.jsonl`。

**2026-10-25 决定：按“环境/index 状态特定异常”处理，不作为可提交的 Milvus bug。**
理由：同一 collection 上请求是**确定性复现**（每次都是 7 行/1 行越界，不是偶发），但同样的数据、schema、query、index 类型在新建 collection/index 上**从零不复现**；不 rebuild 就无法隔离“旧 index 兼容性 / index 损坏 / 运行态”三者。用户决定不 rebuild，也不提 issue；`output/issue_range_radius.md` 已标记 WITHDRAWN，仅留作证据。若以后在完整 index 克隆上复现、或 rebuild 后仍复现，再恢复为 bug 调查。

### 8.5 空结果集上的 `avg()` 返回 1100（按用户判定为特性，不算 bug）

```json
POST /v2/vectordb/entities/query
{"collectionName":"vdbfuzz_m1_full",
 "filter":"(doc_id == 19 && doc_id < 21 && doc_id in [14, 541538852])",
 "outputFields":["avg(doc_id)"],"limit":0}
→ {"code":1100,"message":"... division by zero: count is 0 ..."}
```

同谓词下 `count(*)`=0、`sum/min/max`=null 都正常，只有 `avg` 未判 `count==0`；分组路径正常。
**2026-10-25 决定：按用户判定，这是服务端行为/特性，不算 Milvus bug；不报 issue，`scripts/repro_milvus_avg_empty.py` 已删除。**
（`scripts/probe_milvus_query_agg.py` 仍保留，因为它是聚合面的整体探针，不专属于 avg。）

### 8.6 后续功能

见 [`output/FRAMEWORK.md`](output/FRAMEWORK.md) §4（扩展方向与优先级）。当前排序：
FTS/BM25 → `TEXT_MATCH`/`PHRASE_MATCH` → `run_analyzer`（可提前）→ StructArray 谓词；
searchAggregation 已于 2026-10-26 完成。

## 9. 本次会话改动清单

**新增**
- `src/vdbsmith/runconfig.py`
- `tests/test_runconfig.py`
- `run_config.example.json`
- `scripts/probe_milvus_query_agg.py`、`scripts/probe_milvus_expr_params.py`
- `output/m2_query_agg_probe.txt`、`output/m2_expr_params_probe.txt`

**修改**
- `src/vdbsmith/`：`models.py`、`adapters/base.py`、`adapters/milvus.py`、`randomgen.py`、`generator.py`、`feedback.py`、`oracles.py`、`engine.py`、`cli.py`、`runlog.py`
- `tests/`：`test_adapters.py`、`test_generator.py`、`test_oracles.py`、`test_cli_and_setup.py`
- `scripts/`：`verify_stream_stability.py`、`verify_random_domains.py`
- `README.md`

**删除**
- P0-3 的全部内容（源码/测试/文档/探针/归档）
- 本次对话产生的零散 md：`output/p0-1_empty_avg_1100.md`、`output/p0-2_live_findings.md`（内容并入本文件）
- 本次实跑归档里的生成式 `index.md`（`output/p0-1-smoke*/`、`output/p0-2-*/`、`output/p0-all/`）；其 `summary.json`/`failures.json`/`outcomes.json` 仍在

## 10. 迁移注意事项

1. 先跑 `python scripts\run_tests.py` 确认基线是 **547 OK**（截至 2026-10-27）。
2. 三个旧 P0 只剩两个；不要假设主键族存在，但 **faceted search（SEARCH_AGG）已存在**。
3. 实跑出现 `2042` 或 `prefix` 违规时，先对照 §8 与 `output/FRAMEWORK.md` §3.7，不要当成新 bug。
4. 测试服务器偶发 connection reset / 整机不通（2026-10-24、2026-10-26 各出现过一次，重试或等恢复）。
5. 能力 / 实测 / 计划只看 [`output/FRAMEWORK.md`](output/FRAMEWORK.md)；本文件不再维护这三类内容。

## 11. 2026-10-24 修复（本次会话）

- **8.1 / 8.2 已修**：`MILVUS_SEARCH_PARAM_POOL["ef"]` 去掉 `-1/0`，`refine_k` 去掉 `0.5`；
  `Vocabulary` 新增 `search_param_minimums` / `search_param_min_k`，`bound_search_params()` 在生成
  （`_with_id`，含 hybrid 子请求）和序列化两处把 `ef` 抬到 `max(1, limit+offset)`、`refine_k` 抬到
  `>= 1`。池值独立合法，依赖上界由这一步兜底。受影响页面的 query_id 会变（有意变更，流守卫已同步）。
- **8.3 已修**：`MILVUS_VOCABULARY.topk_prefix_stable=False`；`check_prefix()` 对近似索引静默，
  `offset_window` 未动（该 run 未报）。
- **测试基线 503 OK**；`verify_stream_stability.py` 90/90；`verify_random_domains.py` 通过。
- **新增复现脚本**：`scripts/repro_milvus_range_radius.py`（filtered radius-only range 越界），
  支持 `--from-run` 重放归档；已用本地 mock 验证退出码/输出，实跑待目标恢复。
  `scripts/repro_milvus_avg_empty.py` 曾用于 1100 空 avg，按用户判定（特性，不算 bug）已于 2026-10-25 删除。
- **8.4 未修**：属于 Milvus 服务端问题，脚本用于上报/分析；目标实例
  `172.29.7.236:19530` 在 2026-10-24 15:15 后不可达（curl 000 / ping 失败），实跑验证待恢复。
- **8.5 不再跟踪**：按用户判定为服务端特性，不算 bug。

## 12. 2026-10-26 新增：faceted search 族（`searchAggregation`）

> 能力与实测事实见 [`output/FRAMEWORK.md`](output/FRAMEWORK.md) §2.1/§3.6/§4；探针输出
> `output/m2_search_agg_probe.txt`。本节只记会话上下文。

### 12.1 状态

| 项 | 状态 |
| --- | --- |
| `QueryKind.SEARCH_AGG` | 已实现并保留 |
| `--search-agg-rate`（默认 0）/ run-config 键 / summary 字段 | 已实现 |
| 测试基线 | **547 OK**（`python scripts\run_tests.py`） |
| RNG 流 | generation 90/90、mutation 90/90 identical（rate=0 零消耗） |
| 域检查 | `verify_random_domains.py` 新增 faceted-search 段，全过 |
| 实跑 | 6 seed × 80（`--search-agg-rate 1 --oracle-rate 1`）0 失败 0 违规；纯聚合 100 条、5 族混合 120 条各 0 失败 0 违规 |

### 12.2 必须记住的三条实测事实

1. **响应没有行**：`data` 是每个 query vector 一块 `{buckets:[...]}`，顶层还有 `aggTopks`
   （`len == nq`、和等于桶总数）。`Adapter.rows()` 对这类响应返回 `[]`，检查走
   `Adapter.payload()` + `Observation.payload`（本族带来的地基）。
2. **桶的 `count` 是窗口内计数**：`count == min(真实组基数, topHits.size)`；没有 `topHits` 时
   每桶只聚合 1 个实体且不返回 hits。所以“逐桶精确重算”只在**饱和窗口**下成立。
3. **entry 预算不是 `size*topHits`**：`nq` 参与乘法；有 subAggregation 时本层还要乘
   `sub.size`；子层另有 `nq*size*sub.size*sub.topHits` 的限制；总上限 10000。客户端固化在
   `SearchAggregation.entries(nq)`，生成端按 `budget // nq` 扣。踩错的后果是整批 1100。

### 12.3 oracle

单响应 7 条：`search_agg_shape` / `_bucket_bound` / `_key_unique` / `_count_bound` /
`_metric` / `_hits` / `_order`。跨端点 1 条：`search_agg_matches_query`（同 filter 在
`/entities/query` 上重算 `groupByFields` + 聚合）。门：单 key、无子层、有 topHits、无 range、
profile 完整、`size>=distinct`、`topHits>=最大组基数`；100 条里约 12 条命中。

实跑踩过两次假不变量（已修 + 回归测试）：多键 `topHits.sort` 是**字典序**，逐键全局单调是错的；
`sum` 与 `avg` 只有**同一字段**才能比 `sum == avg*count`。

### 12.4 文件

新增：`scripts/probe_milvus_search_agg.py`、`output/m2_search_agg_probe.txt`、
`output/search-agg-pure/`、`output/search-agg-mixed/`。
修改：`models.py`、`adapters/base.py`、`adapters/milvus.py`、`oracles.py`、`engine.py`、
`randomgen.py`、`generator.py`、`feedback.py`、`cli.py`、`runconfig.py`、`runlog.py`；
测试 6 个文件；`scripts/verify_stream_stability.py`、`scripts/verify_random_domains.py`；
`README.md`。

## 13. 2026-10-27：文档合并

- 五份旧文档（`search_surface.md`、`p2_plan.md`、`m1_support_matrix.md`、
  `m2_search_agg_support_matrix.md`、`next_steps.md`）合并为 **`output/FRAMEWORK.md`** 并删除。
- 本文件不再维护能力/实测/计划三类内容；今后所有能力与计划变更只改 `FRAMEWORK.md`。
- 保留独立文档：`output/issue_*.md`（issue 草稿）、`output/scene_capture_selfcompiled.md`
  （range bug 复现清单）、`output/*_probe*.txt`（证据）。
- 旧 `run_config.full.json` 已合并删除；当前全族入口是 `run_config.search_chaos_combo_m4.json`。

## 14. 2026-12-02：纯 fuzz 重构（oracle 全部移除）

- 主循环改为 **60% fresh / 40% mutation**：`FuzzEngine.run()` 按 `mutate_rate` 从
  `SentQueryQueue` 取一条已发查询，交给 `MutationRegistry` 变异；不再发送 companion 请求。
- 旧 companion delta 提取为：`transforms.py`（纯变换）、`mutations.py`（16 条规则 + 守卫/权重）、
  `queue.py`（FIFO 已发查询队列，`choose()` 是未来指标加权的唯一入口）。
- `oracles.py` 已删除；`QuerySpec.equivalent_filter`、`--oracle-rate`、`--expr-equiv-rate`、
  `oracle_rate`/`expr_equiv_rate` run-config 键、runlog 的 oracle 字段全部移除。
- `--mutate-rate`（默认 0.4）和 `--queue-size`（默认 0 = 不淘汰）新增；`summary.json`
  记录 `generation_counts`、`mutation_rule_counts`、`mutation_fallbacks`、`sent_queue`。
- **负向探针不作为变异 parent**：`SentQueryQueue.choose()` 跳过 `negative is not None` 的条目，
  `MutationRegistry.mutate()` 入口再次拒绝；探针仍入队但仍 fresh 发送。修复了 Qdrant
  `rrf_k_zero` hybrid 被 `hybrid_collapse` 后仍要求 422 的假阳性。
- 测试基线 **751 OK**；`verify_stream_stability.py` generation/mutation 仍 90/90（mutation 是旧
  axis 路径兼容守卫，fuzz 循环不用它）；`verify_random_domains.py` 全过。
- `run_config.expr_equiv_m4.json` 已删除；其余 run config 已迁移，旧键会以 unknown key 退出码 2。
